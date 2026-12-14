"""`itax` — build, align, deploy and evaluate an Income-tax Act, 2025 expert model on Nugen.

itax corpus                 # PDF -> data/corpus/*.txt
itax upload                 # knowledge upload, waits until READY
itax benchmark              # generated benchmark + curated benchmark
itax align --tag llama3b    # alignment project, waits until READY
itax deploy --tag llama3b   # deploy, waits until DEPLOYED
itax evaluate --tag llama3b # aligned vs base model on both benchmarks
itax run                    # all of the above, resumable
itax status | itax ask "..."
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Coroutine
from functools import wraps
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from itax.config import Settings, get_settings
from itax.corpus.build import build as build_corpus
from itax.logging import configure_logging
from itax.nugen.client import (
    JobFailedError,
    NugenAPIError,
    NugenClient,
    deployment_done,
    job_done,
    wait_for,
)
from itax.nugen.models import AlignmentCreateResponse, DeploymentStatus, ResourceStatus
from itax.pipeline.state import AlignmentRecord, PipelineState

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
console = Console()

UPLOAD_BATCH = 8
CURATED = "curated"
GENERATED = "generated"
TagOpt = Annotated[str, typer.Option(help="Name for this alignment run in local state")]

# Chapters an individual taxpayer touches (~43k words). The full Act stays in the RAG index.
CORE_DOCS = [
    "-salaries",
    "-house-property",
    "-capital-gains-2",
    "-other-sources",
    "-deductions-in-respect-of-certain-payments",
    "-rebates-and-reliefs",
    "-special-provisions-relating-to-tax-on-capital-gains",
    "-new-tax-regime",
    "-return-of-income",
    "-procedure-for-assessment-2",
    "-collection-at-source-2",
    "-interest-chargeable",
    "-refunds",
    "schedule-xv-",
]


def _client(s: Settings) -> NugenClient:
    return NugenClient(
        s.nugen_api_key.get_secret_value(), s.nugen_base_url, s.nugen_timeout_s, s.nugen_max_retries
    )


def async_command(fn: Callable[..., Coroutine[Any, Any, None]]) -> Callable[..., None]:
    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        configure_logging(get_settings().log_level)
        asyncio.run(fn(*args, **kwargs))

    return wrapper


def _tick(label: str) -> Callable[[Any], None]:
    def show(st: Any) -> None:
        extra = {
            k: getattr(st, k, None) for k in ("eta_seconds", "queue_position", "pending_before")
        }
        extra_s = " ".join(f"{k}={v}" for k, v in extra.items() if v is not None)
        console.print(f"  [dim]{label}: {st.status} {extra_s}[/]")

    return show


# --------------------------------------------------------------------------- steps


@app.command()
def corpus(
    pdf: Annotated[Path, typer.Option(exists=True)] = Path("data/raw/income-tax-act-2025.pdf"),
) -> None:
    """Extract and split the Act into Nugen-ready plain-text knowledge files."""
    s = get_settings()
    files = build_corpus(pdf, s.corpus_dir)
    words = sum(len(f.read_text().split()) for f in files)
    console.print(f"[green]wrote {len(files)} files, {words:,} words -> {s.corpus_dir}[/]")


MAX_ALIGN_DOCS = 9  # observed: developer-plan alignments with >= 10 documents fail


@app.command()
def pack(
    out_dir: Path = Path("data/corpus_core"),
    n_files: Annotated[int, typer.Option(min=1, max=MAX_ALIGN_DOCS)] = 8,
) -> None:
    """Merge CORE_DOCS chapters into <= 9 files so a single alignment can use all of them."""
    s = get_settings()
    src = [f for f in sorted(s.corpus_dir.glob("*.txt")) if any(i in f.name for i in CORE_DOCS)]
    sizes = [len(f.read_text().split()) for f in src]
    target = sum(sizes) / n_files
    groups: list[list[Path]] = [[]]
    words = 0
    for f, n in zip(src, sizes, strict=True):
        if groups[-1] and words + n / 2 > target and len(groups) < n_files:
            groups.append([])
            words = 0
        groups[-1].append(f)
        words += n
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.txt"):
        old.unlink()
    for i, group in enumerate(groups, 1):
        body = "\n\n".join(f.read_text().strip() for f in group)
        (out_dir / f"core-pack-{i:02d}.txt").write_text(body + "\n", encoding="utf-8")
        console.print(
            f"  core-pack-{i:02d}: {sum(len(f.read_text().split()) for f in group):,} words "
            f"<- {[f.name[:3] for f in group]}"
        )
    console.print(f"[green]packed {len(src)} chapters into {len(groups)} files -> {out_dir}[/]")


async def _upload(
    c: NugenClient, s: Settings, st: PipelineState, corpus_dir: Path | None = None
) -> None:
    files = sorted((corpus_dir or s.corpus_dir).glob("*.txt"))
    if not files:
        raise typer.BadParameter("corpus is empty — run `itax corpus` first")
    pending = [f for f in files if f.name not in st.documents]
    console.print(
        f"[bold]Knowledge[/]: {len(files) - len(pending)} uploaded, {len(pending)} pending"
    )
    for i in range(0, len(pending), UPLOAD_BATCH):
        batch = pending[i : i + UPLOAD_BATCH]
        res = await c.upload_knowledge(batch, category="Income-tax Act 2025")
        for f, doc_id in zip(batch, res.document_ids, strict=True):
            st.documents[f.name] = doc_id
        st.documents_ready = False
        st.save(s.state_file)
        dup = f" ({len(res.duplicates)} duplicates reused)" if res.duplicates else ""
        console.print(f"  uploaded {len(batch)} files{dup}")

    if st.documents_ready:
        return
    for name, doc_id in st.documents.items():
        await wait_for(
            lambda d=doc_id: c.knowledge_status(d),  # type: ignore[misc]
            job_done,
            label=f"knowledge {name}",
            timeout_s=3600,
            interval_s=5,
        )
    st.documents_ready = True
    st.save(s.state_file)
    console.print(f"[green]all {len(st.documents)} documents READY[/]")


@app.command()
@async_command
async def upload(corpus_dir: Path | None = None) -> None:
    """Upload the corpus as Nugen knowledge and wait until every document is READY."""
    s = get_settings()
    st = PipelineState.load(s.state_file)
    async with _client(s) as c:
        await _upload(c, s, st, corpus_dir)


def _doc_for(st: PipelineState, needle: str) -> str:
    return next(d for name, d in st.documents.items() if needle in name)


async def _benchmark(c: NugenClient, s: Settings, st: PipelineState, n_samples: int) -> None:
    if GENERATED not in st.benchmarks:
        # Generate from the chapters an individual taxpayer actually touches.
        topics = [
            "salaries",
            "house-property",
            "capital-gains",
            "deductions-in-respect-of-certain-p",
            "new-tax-regime",
            "rebates",
            "filing-of-return",
            "procedure-for-assessment-1",
            "deduction-and-collection-at-source-1",
            "refunds",
        ]
        doc_ids = sorted({d for name, d in st.documents.items() if any(t in name for t in topics)})
        res = await c.create_benchmark(doc_ids, "itax-2025-generated", n_samples)
        st.benchmarks[GENERATED] = res.benchmark_id
        st.save(s.state_file)
        console.print(f"  generated benchmark {res.benchmark_id} from {len(doc_ids)} documents")
    await wait_for(
        lambda: c.benchmark_status(st.benchmarks[GENERATED]),
        job_done,
        label="benchmark generation",
        timeout_s=3600,
        on_tick=_tick("benchmark"),
    )
    data = await c.benchmark_data(st.benchmarks[GENERATED])
    out = s.data_dir / "benchmark" / "itax_generated.json"
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    console.print(f"  saved generated benchmark -> {out}")

    if CURATED not in st.benchmarks:
        res2 = await c.upload_benchmark(
            s.data_dir / "benchmark" / "itax_curated.json",
            name="itax-2025-curated",
            document_id=_doc_for(st, "salaries"),
            description="Hand-written Q&A; every answer checked against the Gazette text",
        )
        st.benchmarks[CURATED] = res2["benchmark_id"]
        st.save(s.state_file)
        console.print(f"  uploaded curated benchmark {res2['benchmark_id']}")
    console.print(f"[green]benchmarks: {st.benchmarks}[/]")


@app.command()
@async_command
async def benchmark(n_samples: int = typer.Option(60, min=5, max=500)) -> None:
    """Create a Nugen-generated benchmark and upload the curated one."""
    s = get_settings()
    st = PipelineState.load(s.state_file)
    async with _client(s) as c:
        await _benchmark(c, s, st, n_samples)


async def _create_alignment_when_free(c: NugenClient, **kwargs: Any) -> AlignmentCreateResponse:
    """Developer plan runs one alignment at a time (409): wait for the slot, don't fail."""
    for _ in range(120):
        try:
            return await c.create_alignment(**kwargs)
        except NugenAPIError as e:
            if e.status != 409 or "one alignment at a time" not in str(e.detail):
                raise
            console.print("  [yellow]another alignment is running; retrying in 60s[/]")
            await asyncio.sleep(60)
    raise TimeoutError("alignment slot never became free")


async def _align(
    c: NugenClient,
    s: Settings,
    st: PipelineState,
    tag: str,
    base: str,
    include: list[str] | None = None,
    benchmark: bool = True,
) -> None:
    rec = st.alignments.get(tag)
    if rec is not None and rec.status in (ResourceStatus.FAILED, ResourceStatus.STOPPED):
        # A dead job is never resumed: archive it and start a fresh alignment for this tag.
        console.print(f"  previous {tag} alignment {rec.alignment_id} is {rec.status}; retrying")
        st.failed_alignments.append(st.alignments.pop(tag))
        st.save(s.state_file)
        rec = None
    if rec is None:
        if not st.documents_ready:
            raise typer.BadParameter("documents not READY — run `itax upload` first")
        docs = {
            n: d for n, d in st.documents.items() if not include or any(i in n for i in include)
        }
        if not docs:
            raise typer.BadParameter(f"no documents match {include}")
        res = await _create_alignment_when_free(
            c,
            name=f"itax-2025-{tag}",
            base_model_id=base,
            document_ids=list(docs.values()),
            benchmark_id=st.benchmarks.get(GENERATED) if benchmark else None,
            description=f"Income-tax Act, 2025 (India) expert: {len(docs)} Gazette chapters",
        )
        rec = AlignmentRecord(
            alignment_id=res.alignment_id,
            base_model_id=base,
            benchmark_id=st.benchmarks.get(GENERATED),
        )
        st.alignments[tag] = rec
        st.save(s.state_file)
        console.print(f"  alignment {res.alignment_id} created on {base} {res.message or ''}")

        console.print(f"  training on {len(docs)} documents: {sorted(docs)}")

    try:
        final = await wait_for(
            lambda: c.alignment_status(rec.alignment_id),
            job_done,
            label=f"alignment {tag}",
            timeout_s=12 * 3600,
            interval_s=60,
            max_interval_s=300,
            on_tick=_tick(f"alignment {tag}"),
        )
    except JobFailedError:
        project = await c.get_alignment(rec.alignment_id)
        rec.status = project.status
        st.save(s.state_file)
        console.print(f"[red]alignment {tag} FAILED:[/] {project.error}")
        raise
    rec.status = final.status
    st.save(s.state_file)
    project = await c.get_alignment(rec.alignment_id)
    console.print(f"[green]alignment {tag} READY[/] metrics={project.performance_metrics}")


@app.command()
@async_command
async def align(
    tag: TagOpt = "llama3b",
    base_model: str | None = None,
    core: Annotated[bool, typer.Option(help="Train on CORE_DOCS only")] = False,
    include: Annotated[list[str] | None, typer.Option(help="Filename substrings")] = None,
    benchmark: Annotated[bool, typer.Option(help="Attach the generated benchmark")] = True,
) -> None:
    """Create an alignment project and wait for it to finish."""
    s = get_settings()
    st = PipelineState.load(s.state_file)
    async with _client(s) as c:
        await _align(
            c,
            s,
            st,
            tag,
            base_model or s.base_model_id,
            include or (CORE_DOCS if core else None),
            benchmark,
        )


async def _resolve_model_id(c: NugenClient, rec: AlignmentRecord) -> str:
    for m in await c.list_aligned_models():
        if m.alignment_id == rec.alignment_id:
            return m.model_id
    project = await c.get_alignment(rec.alignment_id)
    if project.model_id:
        return project.model_id
    raise RuntimeError(f"no aligned model found for alignment {rec.alignment_id}")


async def _deploy(c: NugenClient, s: Settings, st: PipelineState, tag: str) -> str:
    rec = st.alignments[tag]
    rec.model_id = rec.model_id or await _resolve_model_id(c, rec)
    st.save(s.state_file)
    current = await c.deployment_status(rec.model_id)
    if current.status is DeploymentStatus.DEPLOYED:
        console.print(f"[green]{rec.model_id} already DEPLOYED[/]")
        return rec.model_id
    if current.status is DeploymentStatus.UNDEPLOYED:
        try:
            res = await c.deploy(rec.model_id)
            rec.model_id = res.get("model_id", rec.model_id)
            st.save(s.state_file)
        except NugenAPIError as e:
            if e.status != 400:  # 400 = already deployed/deploying; keep polling
                raise
    console.print(f"  deploying {rec.model_id} (typically 5-15 min)")
    await wait_for(
        lambda: c.deployment_status(rec.model_id or ""),
        deployment_done,
        label=f"deploy {tag}",
        timeout_s=3600,
        interval_s=30,
        on_tick=_tick("deployment"),
    )
    console.print(f"[green]{rec.model_id} DEPLOYED[/]")
    return rec.model_id


@app.command()
@async_command
async def deploy(tag: TagOpt = "llama3b") -> None:
    """Deploy the aligned model for a tag and wait until it serves inference."""
    s = get_settings()
    st = PipelineState.load(s.state_file)
    async with _client(s) as c:
        await _deploy(c, s, st, tag)


async def _evaluate(c: NugenClient, s: Settings, st: PipelineState, tag: str) -> None:
    rec = st.alignments[tag]
    if not rec.model_id:
        raise typer.BadParameter(f"{tag} has no model yet — run `itax deploy --tag {tag}`")
    for bench_tag, bench_id in st.benchmarks.items():
        if bench_tag not in rec.evaluations:
            ev = await c.create_evaluation(
                rec.model_id,
                bench_id,
                f"itax-{tag}-vs-base-{bench_tag}",
                baseline_model_id=rec.base_model_id,
            )
            rec.evaluations[bench_tag] = ev.evaluation_id
            st.save(s.state_file)
            console.print(f"  evaluation {ev.evaluation_id} on {bench_tag} benchmark")

    out_dir = s.data_dir / "evaluations"
    out_dir.mkdir(exist_ok=True)
    for bench_tag, ev_id in rec.evaluations.items():
        await wait_for(
            lambda e=ev_id: c.evaluation_status(e),  # type: ignore[misc]
            job_done,
            label=f"evaluation {bench_tag}",
            timeout_s=3 * 3600,
            interval_s=30,
            on_tick=_tick(f"eval {bench_tag}"),
        )
        results = await c.evaluation_results(ev_id)
        path = out_dir / f"{tag}-{bench_tag}.json"
        path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        console.print(f"[green]evaluation {bench_tag} done[/] -> {path}")


@app.command()
@async_command
async def evaluate(tag: TagOpt = "llama3b") -> None:
    """Score the aligned model against its base model on every benchmark."""
    s = get_settings()
    st = PipelineState.load(s.state_file)
    async with _client(s) as c:
        await _evaluate(c, s, st, tag)


@app.command()
@async_command
async def run(
    tag: TagOpt = "llama3b",
    base_model: str | None = None,
    n_samples: int = 60,
) -> None:
    """Full pipeline, resumable: upload -> benchmark -> align -> deploy -> evaluate."""
    s = get_settings()
    st = PipelineState.load(s.state_file)
    async with _client(s) as c:
        await _upload(c, s, st)
        await _benchmark(c, s, st, n_samples)
        await _align(c, s, st, tag, base_model or s.base_model_id)
        await _deploy(c, s, st, tag)
        await _evaluate(c, s, st, tag)


@app.command()
@async_command
async def status() -> None:
    """Show remote status of everything recorded in local state."""
    s = get_settings()
    st = PipelineState.load(s.state_file)
    t = Table("resource", "id", "status")
    async with _client(s) as c:
        t.add_row(
            "knowledge", f"{len(st.documents)} documents", "READY" if st.documents_ready else "?"
        )
        for tag, bid in st.benchmarks.items():
            t.add_row(f"benchmark/{tag}", bid, (await c.benchmark_status(bid)).status)
        for tag, rec in st.alignments.items():
            t.add_row(
                f"alignment/{tag}",
                rec.alignment_id,
                (await c.alignment_status(rec.alignment_id)).status,
            )
            if rec.model_id:
                t.add_row(
                    f"model/{tag}", rec.model_id, (await c.deployment_status(rec.model_id)).status
                )
            for btag, eid in rec.evaluations.items():
                t.add_row(f"eval/{tag}/{btag}", eid, (await c.evaluation_status(eid)).status)
    console.print(t)


@app.command()
@async_command
async def ask(question: str, tag: TagOpt = "llama3b", rag: bool = True) -> None:
    """Ask the deployed expert model a question (with retrieval from the Act by default)."""
    from itax.rag.service import TaxQA

    s = get_settings()
    st = PipelineState.load(s.state_file)
    model_id = s.model_id or st.alignments[tag].model_id
    if not model_id:
        raise typer.BadParameter("no deployed model id")
    async with _client(s) as c:
        qa = TaxQA.from_corpus(c, model_id, s.corpus_dir)
        ans = await qa.answer(question, use_retrieval=rag)
    console.print(ans.answer)
    console.print(
        f"\n[dim]confidence={ans.confidence} sources={[x.citation for x in ans.sources]}[/]"
    )


@app.command("eval-system")
@async_command
async def eval_system(
    models: Annotated[list[str], typer.Option("--model", help="Model ids to compare")],
    benchmark: Path = Path("data/benchmark/itax_curated.json"),
    rag_only: bool = False,
    tag: str = "",
) -> None:
    """Score retrieval + model on the curated benchmark by key-fact recall."""
    from itax.pipeline import evaluate_local as ev
    from itax.rag.index import ActIndex

    s = get_settings()
    index = ActIndex.from_dir(s.corpus_dir)
    table = Table("model", "retrieval", "n", "fact recall", "fully correct", "confidence", "p50 ms")
    summary: dict[str, Any] = {}
    async with _client(s) as c:
        for model in models:
            for rag in (True,) if rag_only else (False, True):
                rows = await ev.run(c, index, model, benchmark, use_retrieval=rag)
                label = f"{model.split('/')[-1]}-{'rag' if rag else 'closed'}{tag}"
                ev.save(rows, s.data_dir / "evaluations" / f"system-{label}.json")
                m = ev.summarise(rows)
                summary[label] = m
                table.add_row(
                    model,
                    "on" if rag else "off",
                    str(m["n"]),
                    f"{m['fact_recall']:.0%}",
                    f"{m['fully_correct']:.0%}",
                    str(m["mean_confidence"]),
                    str(m["p50_latency_ms"]),
                )
                console.print(f"  done {label}: {m}")
    out = s.data_dir / "evaluations" / "system-summary.json"
    previous = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps({**previous, **summary}, indent=2))
    console.print(table)


@app.command("base-models")
@async_command
async def base_models() -> None:
    """List base models with alignment / inference readiness."""
    s = get_settings()
    async with _client(s) as c:
        t = Table("model_id", "params", "align", "infer", "type")
        for m in await c.list_base_models(limit=100):
            t.add_row(
                m.model_id,
                m.parameters or "",
                str(m.alignment_ready),
                str(m.inference_ready),
                m.type or "",
            )
    console.print(t)


if __name__ == "__main__":
    app()
