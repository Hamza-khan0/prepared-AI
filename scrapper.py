from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urljoin, urlparse, urlunparse

try:
    import requests
    from bs4 import BeautifulSoup
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
except ImportError as exc:  # pragma: no cover - startup help only
    missing = exc.name or "required package"
    raise SystemExit(
        f"Missing dependency: {missing}. Install dependencies with:\n"
        f"  python -m pip install requests beautifulsoup4"
    ) from exc


BASE_URL = "https://www.savemyexams.com"

LEVELS = {
    "igcse": {
        "label": "IGCSE",
        "folder": "IGCSE",
        "index_url": f"{BASE_URL}/igcse/boards/edexcel/past-papers/",
        "prefix": "Edexcel IGCSE",
        "path_prefix": "/igcse/",
    },
    "a-level": {
        "label": "A Level",
        "folder": "A Levels",
        "index_url": f"{BASE_URL}/a-level/boards/edexcel/past-papers/",
        "prefix": "Edexcel A Level",
        "path_prefix": "/a-level/",
    },
}

CHECKPOINT_VERSION = 1
DEFAULT_WORKERS = 8
DEFAULT_CHECKPOINT_EVERY = 10
REQUEST_TIMEOUT = 45
CHUNK_SIZE = 1024 * 256

_thread_local = threading.local()


@dataclass(frozen=True)
class SubjectPage:
    level_key: str
    level_label: str
    level_folder: str
    url: str
    name_hint: str


@dataclass(frozen=True)
class RawPaper:
    level_key: str
    level_label: str
    level_folder: str
    subject: str
    subject_url: str
    pdf_url: str
    link_text: str


@dataclass(frozen=True)
class DownloadTask:
    task_id: str
    level_key: str
    level_label: str
    subject: str
    subject_url: str
    pdf_url: str
    link_text: str
    destination: Path


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def sanitize_filename(value: str, fallback: str = "untitled") -> str:
    value = unquote(value)
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", value)
    value = re.sub(r"\s+", " ", value).strip(" .")
    value = value[:180].strip(" .")
    return value or fallback


def slug_title(slug: str) -> str:
    words = [part for part in slug.split("-") if part]
    keep_upper = {"ict", "pe"}
    titled = [word.upper() if word in keep_upper else word.capitalize() for word in words]
    return " ".join(titled)


def subject_from_url(url: str) -> str:
    parts = [part for part in urlparse(url).path.strip("/").split("/") if part]
    if len(parts) < 4:
        return "Unknown Subject"

    try:
        edexcel_at = parts.index("edexcel")
    except ValueError:
        return slug_title(parts[1])

    subject_parts = parts[1:edexcel_at] + parts[edexcel_at + 1 : -1]
    return " - ".join(slug_title(part) for part in subject_parts) or "Unknown Subject"


def strip_subject_name(text: str, prefix: str, fallback_url: str) -> str:
    name = clean_text(text)
    if name.lower().startswith(prefix.lower()):
        name = name[len(prefix) :].strip()
    name = re.sub(r"\s+Past Papers\s*$", "", name, flags=re.IGNORECASE).strip()
    return name or subject_from_url(fallback_url)


def normalize_url(url: str) -> str:
    parsed = urlparse(urljoin(BASE_URL, url))
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", parsed.query, ""))


def short_hash(value: str, length: int = 10) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:length]


def get_session() -> requests.Session:
    session = getattr(_thread_local, "session", None)
    if session is not None:
        return session

    retry = Retry(
        total=4,
        connect=4,
        read=4,
        status=4,
        backoff_factor=0.7,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36"
            ),
            "Accept": "text/html,application/pdf,*/*;q=0.8",
        }
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    _thread_local.session = session
    return session


def fetch_html(url: str) -> str:
    response = get_session().get(url, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.text


class Checkpoint:
    def __init__(self, path: Path, save_every: int) -> None:
        self.path = path
        self.save_every = max(1, save_every)
        self.lock = threading.Lock()
        self.completed_since_save = 0
        self.data: dict[str, Any] = {
            "version": CHECKPOINT_VERSION,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "downloaded": {},
            "failed": {},
            "subjects": {},
        }
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict):
            raise ValueError(f"Checkpoint is not a JSON object: {self.path}")

        self.data.update(loaded)
        self.data.setdefault("downloaded", {})
        self.data.setdefault("failed", {})
        self.data.setdefault("subjects", {})

    def save(self) -> None:
        with self.lock:
            self._save_locked()

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data["updated_at"] = utc_now()

        fd, temp_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.",
            suffix=".tmp",
            dir=str(self.path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.data, handle, indent=2, sort_keys=True)
                handle.write("\n")
            os.replace(temp_name, self.path)
        finally:
            if os.path.exists(temp_name):
                os.remove(temp_name)

    def is_done(self, task: DownloadTask, overwrite: bool) -> bool:
        with self.lock:
            item = self.data["downloaded"].get(task.task_id)
        if not item or overwrite:
            return False

        saved_path = Path(item.get("path", ""))
        current_path = task.destination
        return (
            saved_path.exists()
            and saved_path.stat().st_size > 0
            and saved_path.resolve() == current_path.resolve()
        )

    def remember_subject(self, subject: SubjectPage) -> None:
        with self.lock:
            self.data["subjects"][subject.url] = {
                "level": subject.level_label,
                "name_hint": subject.name_hint,
                "url": subject.url,
            }

    def mark_downloaded(
        self,
        task: DownloadTask,
        *,
        bytes_written: int,
        status: str,
    ) -> None:
        with self.lock:
            self.data["downloaded"][task.task_id] = {
                "status": status,
                "level": task.level_label,
                "subject": task.subject,
                "source": task.pdf_url,
                "subject_url": task.subject_url,
                "path": str(task.destination),
                "bytes": bytes_written,
                "completed_at": utc_now(),
            }
            self.data["failed"].pop(task.task_id, None)
            self.completed_since_save += 1
            if self.completed_since_save >= self.save_every:
                self.completed_since_save = 0
                self._save_locked()

    def mark_failed(self, task: DownloadTask, error: str) -> None:
        with self.lock:
            self.data["failed"][task.task_id] = {
                "level": task.level_label,
                "subject": task.subject,
                "source": task.pdf_url,
                "subject_url": task.subject_url,
                "path": str(task.destination),
                "error": error,
                "failed_at": utc_now(),
            }


def discover_subjects(level_key: str) -> list[SubjectPage]:
    config = LEVELS[level_key]
    html = fetch_html(config["index_url"])
    soup = BeautifulSoup(html, "html.parser")

    subjects: dict[str, set[str]] = {}
    for link in soup.find_all("a"):
        href = link.get("href")
        text = clean_text(link.get_text(" ", strip=True))
        if not href or not text:
            continue

        url = normalize_url(href)
        parsed_path = urlparse(url).path
        if not (
            parsed_path.startswith(config["path_prefix"])
            and "/edexcel/" in parsed_path
            and parsed_path.endswith("/past-papers/")
            and text.lower().startswith(config["prefix"].lower())
            and text.lower().endswith("past papers")
        ):
            continue

        subjects.setdefault(url, set()).add(strip_subject_name(text, config["prefix"], url))

    result: list[SubjectPage] = []
    for url, names in sorted(subjects.items()):
        if len(names) == 1:
            name = next(iter(names))
        else:
            name = subject_from_url(url)
        result.append(
            SubjectPage(
                level_key=level_key,
                level_label=config["label"],
                level_folder=config["folder"],
                url=url,
                name_hint=name,
            )
        )
    return result


def subject_title_from_page(soup: BeautifulSoup, subject: SubjectPage) -> str:
    heading = soup.find("h1")
    if not heading:
        return subject.name_hint

    title = clean_text(heading.get_text(" ", strip=True))
    title = re.sub(r"\s+Past Papers\s*$", "", title, flags=re.IGNORECASE)
    title = re.sub(r"^Edexcel\s+", "", title, flags=re.IGNORECASE)
    title = re.sub(rf"^{re.escape(subject.level_label)}\s+Edexcel\s+", "", title, flags=re.IGNORECASE)
    title = re.sub(rf"^Edexcel\s+{re.escape(subject.level_label)}\s+", "", title, flags=re.IGNORECASE)
    title = re.sub(rf"^{re.escape(subject.level_label)}\s+", "", title, flags=re.IGNORECASE)
    title = title.replace("(Pearson)", "").strip()
    return title or subject.name_hint


def extract_pdf_url(href: str) -> str | None:
    full_url = normalize_url(href)
    parsed = urlparse(full_url)
    query = parse_qs(parsed.query)

    if "pdf" in query and query["pdf"]:
        return normalize_url(query["pdf"][0])

    if parsed.path.lower().endswith(".pdf"):
        return full_url

    return None


def scrape_subject_page(subject: SubjectPage) -> list[RawPaper]:
    html = fetch_html(subject.url)
    soup = BeautifulSoup(html, "html.parser")
    subject_name = subject_title_from_page(soup, subject)

    papers: dict[str, RawPaper] = {}
    for link in soup.find_all("a"):
        href = link.get("href")
        if not href:
            continue

        pdf_url = extract_pdf_url(href)
        if not pdf_url:
            continue

        link_text = clean_text(link.get_text(" ", strip=True)) or "Past Paper"
        task_key = f"{subject.level_key}|{subject_name}|{pdf_url}"
        papers[task_key] = RawPaper(
            level_key=subject.level_key,
            level_label=subject.level_label,
            level_folder=subject.level_folder,
            subject=subject_name,
            subject_url=subject.url,
            pdf_url=pdf_url,
            link_text=link_text,
        )

    return list(papers.values())


def pdf_filename_from_url(url: str) -> str:
    parsed = urlparse(url)
    name = Path(unquote(parsed.path)).name
    name = sanitize_filename(name, fallback=f"paper-{short_hash(url)}.pdf")
    if not name.lower().endswith(".pdf"):
        name = f"{name}.pdf"
    return name


def prepare_download_tasks(raw_papers: list[RawPaper], output_dir: Path) -> list[DownloadTask]:
    tasks: list[DownloadTask] = []
    used_destinations: dict[str, str] = {}
    seen_ids: set[str] = set()

    for paper in sorted(raw_papers, key=lambda item: (item.level_label, item.subject, item.pdf_url)):
        subject_folder = output_dir / paper.level_folder / sanitize_filename(paper.subject, "Unknown Subject")
        filename = pdf_filename_from_url(paper.pdf_url)
        destination = subject_folder / filename
        destination_key = str(destination).lower()

        if destination_key in used_destinations and used_destinations[destination_key] != paper.pdf_url:
            stem = destination.stem
            suffix = destination.suffix or ".pdf"
            destination = subject_folder / f"{stem}-{short_hash(paper.pdf_url, 8)}{suffix}"
            destination_key = str(destination).lower()

        used_destinations[destination_key] = paper.pdf_url
        task_id = f"{paper.level_key}|{paper.subject}|{paper.pdf_url}"
        if task_id in seen_ids:
            continue
        seen_ids.add(task_id)

        tasks.append(
            DownloadTask(
                task_id=task_id,
                level_key=paper.level_key,
                level_label=paper.level_label,
                subject=paper.subject,
                subject_url=paper.subject_url,
                pdf_url=paper.pdf_url,
                link_text=paper.link_text,
                destination=destination,
            )
        )

    return tasks


def download_pdf(task: DownloadTask, checkpoint: Checkpoint, overwrite: bool) -> tuple[str, DownloadTask, str]:
    if checkpoint.is_done(task, overwrite):
        return "checkpoint", task, "already in checkpoint"

    if task.destination.exists() and task.destination.stat().st_size > 0 and not overwrite:
        checkpoint.mark_downloaded(
            task,
            bytes_written=task.destination.stat().st_size,
            status="existing",
        )
        return "existing", task, "already exists on disk"

    task.destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = task.destination.with_name(f".{task.destination.name}.{short_hash(task.pdf_url, 8)}.part")
    bytes_written = 0

    try:
        with get_session().get(task.pdf_url, timeout=REQUEST_TIMEOUT, stream=True) as response:
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "")
            if content_type and "text/html" in content_type.lower():
                raise ValueError(f"expected PDF but got Content-Type {content_type!r}")

            with temp_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    bytes_written += len(chunk)

        if bytes_written == 0:
            raise ValueError("downloaded zero bytes")

        os.replace(temp_path, task.destination)
        checkpoint.mark_downloaded(task, bytes_written=bytes_written, status="downloaded")
        return "downloaded", task, f"{bytes_written} bytes"
    except Exception as exc:  # noqa: BLE001 - record each failed paper and continue
        if temp_path.exists():
            temp_path.unlink()
        checkpoint.mark_failed(task, str(exc))
        return "failed", task, str(exc)


def print_progress(done: int, total: int, status: str, task: DownloadTask, detail: str) -> None:
    print(
        f"[{done}/{total}] {status:10} "
        f"{task.level_label} / {task.subject} / {task.destination.name} ({detail})",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape Edexcel A Level and IGCSE past paper PDFs from Save My Exams."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("edexcel_pastpapers"),
        help="Root output folder. Default: edexcel_pastpapers",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint JSON path. Default: <output>/checkpoint.json",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Number of simultaneous workers. Default: 8",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=DEFAULT_CHECKPOINT_EVERY,
        help="Save progress after this many completed papers. Default: 10",
    )
    parser.add_argument(
        "--level",
        choices=("all", "igcse", "a-level"),
        default="all",
        help="Which level to scrape. Default: all",
    )
    parser.add_argument(
        "--subject",
        action="append",
        default=[],
        help="Optional case-insensitive subject name filter. Can be used more than once.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max number of PDFs to download, useful for testing.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Discover papers and show counts without downloading PDFs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download PDFs even when checkpoint or files already exist.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output.resolve()
    checkpoint_path = (args.checkpoint or output_dir / "checkpoint.json").resolve()
    worker_count = max(1, args.workers)
    checkpoint = Checkpoint(checkpoint_path, args.checkpoint_every)

    level_keys = ["igcse", "a-level"] if args.level == "all" else [args.level]
    print(f"Output folder: {output_dir}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Workers: {worker_count}")

    subjects: list[SubjectPage] = []
    for level_key in level_keys:
        discovered = discover_subjects(level_key)
        subjects.extend(discovered)
        print(f"Discovered {len(discovered)} {LEVELS[level_key]['label']} Edexcel subject pages.")
        for subject in discovered:
            checkpoint.remember_subject(subject)
    checkpoint.save()

    filters = [item.casefold() for item in args.subject]
    if filters:
        subjects = [
            subject
            for subject in subjects
            if any(pattern in subject.name_hint.casefold() for pattern in filters)
        ]
        print(f"Subject filter kept {len(subjects)} subject pages.")

    raw_papers: list[RawPaper] = []
    print("Scraping subject pages for PDF links...")
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_to_subject = {executor.submit(scrape_subject_page, subject): subject for subject in subjects}
        for future in as_completed(future_to_subject):
            subject = future_to_subject[future]
            try:
                found = future.result()
                raw_papers.extend(found)
                print(f"  {subject.level_label} / {subject.name_hint}: {len(found)} PDFs")
            except Exception as exc:  # noqa: BLE001 - keep scraping other subjects
                print(f"  FAILED {subject.level_label} / {subject.name_hint}: {exc}")

    tasks = prepare_download_tasks(raw_papers, output_dir)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    print(f"Prepared {len(tasks)} unique PDF download tasks.")
    if args.dry_run:
        checkpoint.save()
        print("Dry run complete. No PDFs were downloaded.")
        return 0

    counts = {"downloaded": 0, "existing": 0, "checkpoint": 0, "failed": 0}
    try:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(download_pdf, task, checkpoint, args.overwrite) for task in tasks]
            for done, future in enumerate(as_completed(futures), start=1):
                status, task, detail = future.result()
                counts[status] = counts.get(status, 0) + 1
                print_progress(done, len(tasks), status, task, detail)
    except KeyboardInterrupt:
        print("Interrupted. Saving checkpoint before exiting...")
        checkpoint.save()
        raise
    finally:
        checkpoint.save()

    print("\nFinished.")
    print(
        "Summary: "
        f"{counts['downloaded']} downloaded, "
        f"{counts['existing']} already on disk, "
        f"{counts['checkpoint']} resumed from checkpoint, "
        f"{counts['failed']} failed."
    )
    if counts["failed"]:
        print(f"Failed items are recorded in {checkpoint_path}. Re-run the script to retry them.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
