

import argparse
import glob
import multiprocessing as mp
import os
import re
import sys
import threading
from tempfile import TemporaryDirectory

from common_pile.write import ShardParallelProcessor
import pylatexenc.latex2text
from tqdm import tqdm


# ─── Timeout Utility ─────────────────────────────────────────────────────────
def run_with_timeout(func, args=(), kwargs=None, timeout=30):
    """Run a function with a timeout.

    Returns (result, True) on success, (None, False) on timeout.
    Raises the original exception if the function raises one.
    """
    kwargs = kwargs or {}
    result = [None]
    error = [None]

    def target():
        try:
            result[0] = func(*args, **kwargs)
        except Exception as e:
            error[0] = e

    thread = threading.Thread(target=target)
    thread.daemon = True
    thread.start()
    thread.join(timeout)

    if thread.is_alive():
        return None, False  # Timed out
    if error[0] is not None:
        raise error[0]
    return result[0], True  # Success


# ─── CLI Arguments ───────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description="Preprocess raw arxiv in the dolma format."
)
parser.add_argument(
    "--input",
    default="Input",
    help="The input directory.",
)
parser.add_argument(
    "--output",
    default="Output",
    help="The output directory.",
)
parser.add_argument(
    "--overwrite",
    action="store_true",
    help="Should we overwrite previously processed examples?",
)
parser.add_argument(
    "--debug",
    action="store_true",
    help="Should we log when documents are not changed by preprocessing.",
)
parser.add_argument(
    "--processes",
    type=int,
    default=max(1, int(mp.cpu_count() * 0.8)),
    help="Number of processors for multicore.",
)
parser.add_argument(
    "--max-recursion-depth",
    type=int,
    default=4000,
    help="Maximum recursion depth for LaTeX parsing.",
)
parser.add_argument(
    "--timeout",
    type=int,
    default=30,
    help="Maximum seconds per document for LaTeX conversion (default: 30).",
)
parser.add_argument(
    "--sample-debug",
    type=str,
    default="",
    help="Debug specific document ID (e.g., '0704.0002')",
)


# ─── LaTeX Context ───────────────────────────────────────────────────────────
# Named function instead of lambda — safe for pickling with multiprocessing
def _table_verbatim(node, **kwargs):
    """Keep table environments as raw LaTeX verbatim text."""
    return node.latex_verbatim()


l2t_db = pylatexenc.latex2text.get_default_latex_context_db()
l2t_db.add_context_category(
    "overrides",
    prepend=True,
    macros=[
        pylatexenc.latex2text.MacroTextSpec("maketitle"),
        pylatexenc.latex2text.MacroTextSpec("newcommand"),
        pylatexenc.latex2text.MacroTextSpec("renewcommand"),
        pylatexenc.latex2text.MacroTextSpec("psfig"),
        pylatexenc.latex2text.MacroTextSpec("epsfig"),
        pylatexenc.latex2text.MacroTextSpec("label"),
        pylatexenc.latex2text.MacroTextSpec("includegraphics"),
        pylatexenc.latex2text.MacroTextSpec("url"),
        pylatexenc.latex2text.MacroTextSpec("nolinkurl"),
        pylatexenc.latex2text.MacroTextSpec("bibliographystyle"),
        pylatexenc.latex2text.MacroTextSpec("bibliography"),
        pylatexenc.latex2text.MacroTextSpec("input"),
        pylatexenc.latex2text.MacroTextSpec("include"),
        pylatexenc.latex2text.MacroTextSpec("footnote"),
        pylatexenc.latex2text.MacroTextSpec("cite", simplify_repl="[cite]"),
        pylatexenc.latex2text.MacroTextSpec("ref", simplify_repl="[]"),
    ],
    environments=[
        pylatexenc.latex2text.EnvironmentTextSpec("array"),
        pylatexenc.latex2text.EnvironmentTextSpec("pmatrix"),
        pylatexenc.latex2text.EnvironmentTextSpec("bmatrix"),
        pylatexenc.latex2text.EnvironmentTextSpec("smallmatrix"),
        pylatexenc.latex2text.EnvironmentTextSpec("tikzpicture", discard=True),
        pylatexenc.latex2text.EnvironmentTextSpec("figure", discard=True),
        pylatexenc.latex2text.EnvironmentTextSpec("figure*", discard=True),
        pylatexenc.latex2text.EnvironmentTextSpec(
            "table", discard=False, simplify_repl=_table_verbatim
        ),
        pylatexenc.latex2text.EnvironmentTextSpec(
            "table*", discard=False, simplify_repl=_table_verbatim
        ),
        pylatexenc.latex2text.EnvironmentTextSpec(
            "tabular", discard=False, simplify_repl=_table_verbatim
        ),
        pylatexenc.latex2text.EnvironmentTextSpec(
            "tabular*", discard=False, simplify_repl=_table_verbatim
        ),
        pylatexenc.latex2text.EnvironmentTextSpec(
            "longtable", discard=False, simplify_repl=_table_verbatim
        ),
        pylatexenc.latex2text.EnvironmentTextSpec(
            "longtable*", discard=False, simplify_repl=_table_verbatim
        ),
    ],
)

# ─── Reusable Converter (created once, used for every document) ──────────────
_converter = pylatexenc.latex2text.LatexNodes2Text(
    math_mode="verbatim",
    latex_context=l2t_db,
    strict_latex_spaces=False,
    keep_braced_groups=False,
)


# ─── Preprocessing Functions ─────────────────────────────────────────────────
def preprocess_latex(latex_text):
    """Preprocess LaTeX text to remove problematic constructs and redact PII macros."""
    # 1. Remove comments
    latex_text = re.sub(r"(?<!\\)%.*", "", latex_text)

    # 2. Handle \vskip/\hskip dimension noise
    latex_text = re.sub(
        r"\\(?:v|h)skip\s*[-+]?(?:\d*\.?\d+)\s*(?:pt|pc|in|bp|cm|mm|dd|cc|sp|em|ex|en)",
        "",
        latex_text,
    )
    latex_text = re.sub(
        r"\\(?:v|h)size\s*[-+]?(?:\d*\.?\d+)\s*(?:pt|pc|in|bp|cm|mm|dd|cc|sp|em|ex|en)",
        "",
        latex_text,
    )
    latex_text = re.sub(r"\\(?:v|h)fill|\\(?:v|h)size", "", latex_text)

    # 3. Clean up figure metadata remnants (e.g. figure=fig.ps, width=160mm, etc)
    latex_text = re.sub(
        r"(?i)(?:figure|width|height|angle|scale)\s*=\s*[^,\]}\s]+", "", latex_text
    )
    latex_text = re.sub(r"\\(?:ps|eps)fig\{[^}]*\}", "", latex_text)
    latex_text = re.sub(r"\\documentclass(\[[^\]]*\])?\{[^}]*\}", "", latex_text)
    latex_text = re.sub(r"\\documentstyle(\[[^\]]*\])?\{[^}]*\}", "", latex_text)

    # 4. Redact PII macros before parsing (ensures complete anonymization of args)
    latex_text = re.sub(
        r"\\author\{(?:[^{}]|\{[^{}]*\})*\}", "[AUTHOR] ", latex_text, flags=re.DOTALL
    )
    latex_text = re.sub(
        r"\\affiliation\{.*?\}", "[AFFILIATION] ", latex_text, flags=re.DOTALL
    )
    latex_text = re.sub(
        r"\\address\{.*?\}", "[ADDRESS] ", latex_text, flags=re.DOTALL
    )
    latex_text = re.sub(r"\\email\{.*?\}", "[EMAIL] ", latex_text, flags=re.DOTALL)
    latex_text = re.sub(r"\\thanks\{.*?\}", "[THANKS] ", latex_text, flags=re.DOTALL)
    latex_text = re.sub(r"\\phone\{.*?\}", "[PHONE] ", latex_text, flags=re.DOTALL)
    latex_text = re.sub(r"\\fax\{.*?\}", "[FAX] ", latex_text, flags=re.DOTALL)

    # 5. Strip unknown macro backslashes for common stellar evolution symbols
    latex_text = re.sub(
        r"\\(Msun|Menv|Mstar|Mc|McSN|tMS|tBGB|tHe|tHeMS|tinf|Mdot|Rdot|Mtot|Lsun|Rsun|Zsun|dov)",
        r"\1",
        latex_text,
    )

    # 6. Normalize non-breaking spaces
    latex_text = latex_text.replace("~", " ")
    latex_text = latex_text.replace("\u00a0", " ")

    return latex_text


def extract_document_content(latex_text):
    """Extract content, prioritizing Abstract markers first."""
    # 1. PRIORITY 1: Look for Abstract markers first
    ABSTRACT_START_MARKERS = [
        r"\\begin\{abstract\}",
        r"\\abstract\{",
        r"\\Abstract\{",
        r"\\section\*\{Abstract\}",
        r"\\section\{Abstract\}",
    ]
    document = None
    for marker in ABSTRACT_START_MARKERS:
        match = re.search(marker, latex_text, re.IGNORECASE)
        if match:
            document = latex_text[match.end() :]
            break

    # 2. PRIORITY 2: If no abstract, try to find the document body
    if document is None:
        document_match = re.search(
            r"\\begin\{document\}(.*?)\\end\{document\}", latex_text, re.DOTALL
        )
        if document_match:
            document = document_match.group(1)
        else:
            document = latex_text

    # 3. Remove bibliography section
    BIB_MARKERS = [
        r"\\begin\{thebibliography\}",
        r"\\begin\{references\}",
        r"\\bibliography\{",
        r"\\thebibliography",
        r"\\section\{References\}",
        r"\\section\*\{References\}",
    ]
    for marker in BIB_MARKERS:
        end_match = re.search(marker, document, re.IGNORECASE)
        if end_match:
            document = document[: end_match.start()]
            break

    return document


def clean_text(text, debug=False, doc_id="unknown"):
    """Clean and normalize the extracted text, adding PII removal and content check."""
    if not text or not text.strip():
        return None

    # 1. Normalize citation and reference markers
    text = re.sub(r"<cit\.?>", "[cite]", text)
    text = re.sub(r"<ref>", "[ref]", text)

    # 2. Remove email addresses from plain text
    text = re.sub(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", "[EMAIL]", text)

    # 3. Remove phone and fax numbers from plain text
    text = re.sub(
        r"(?i)(?:tel(?:ephone)?|fax|phone):?\s?[\+\d\(\)][- \d\(\)]{5,30}[-\d\(\)](?:\s?ext\.?\s?\d+)?",
        "[PHONE/FAX]",
        text,
    )

    # 4. Standardize whitespace
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 5. Content density check (filter out non-text/garbage)
    content_chars = len(re.sub(r'[^\w\s.,;:!?()\[\]{}\"-]', "", text))
    if content_chars < 10:
        return None

    return text.strip()


# ─── Parallel Processor ─────────────────────────────────────────────────────
class ArxivParallel(ShardParallelProcessor):
    @classmethod
    def process_example(cls, example, **kwargs):
        logger = cls.get_logger()
        doc_id = example.get("id", "unknown")
        timeout = kwargs.get("timeout", 30)
        debug_this_doc = kwargs.get("sample_debug") and doc_id == kwargs.get(
            "sample_debug"
        )

        try:
            latex = example["text"]
            if not latex or not latex.strip():
                return None

            # Set recursion limit for safety
            original_limit = sys.getrecursionlimit()
            sys.setrecursionlimit(kwargs.get("max_recursion_depth", 4000))

            try:
                # Preprocess LaTeX
                latex = preprocess_latex(latex)

                # Extract main content
                document = extract_document_content(latex)

                # Convert LaTeX to text with timeout protection
                print(f"[CONVERTING] {doc_id} | size={len(document)}", flush=True)
                text, success = run_with_timeout(
                    _converter.latex_to_text, args=(document,), timeout=timeout
                )
                if not success:
                    print(
                        f"[TIMEOUT] {doc_id} — skipped (took >{timeout}s)", flush=True
                    )
                    return None
                print(f"[DONE] {doc_id}", flush=True)

                # Clean up and Anonymize
                cleaned_text = clean_text(
                    text, debug=debug_this_doc, doc_id=doc_id
                )
                if not cleaned_text:
                    return None

                example["text"] = cleaned_text
                return example

            finally:
                sys.setrecursionlimit(original_limit)

        except (RecursionError, IndexError, TypeError, KeyError) as e:
            print(f"[SKIP] {doc_id} — {type(e).__name__}: {e}", flush=True)
            return None

        except Exception as e:
            logger.warning(f"Failed to process document {doc_id}: {e}")
            return None


# ─── Main ────────────────────────────────────────────────────────────────────
def main(args):
    with TemporaryDirectory() as tempdir:
        # Resolve input path
        input_path = os.path.join(args.input, "*_arxiv.jsonl.gz")
        # Check for 'documents' subfolder (Dolma style)
        dolma_path = os.path.join(args.input, "documents", "*_arxiv.jsonl.gz")
        potential_files = glob.glob(dolma_path)
        if potential_files:
            input_path = dolma_path

        input_shards = sorted(glob.glob(input_path))
        print(f"Found {len(input_shards)} input shards at {input_path}")

        if not input_shards:
            print("ERROR: No input shards found! Check your --input path.")
            return

        for shard in tqdm(input_shards, desc="Preprocessing shards"):
            try:
                processors = ArxivParallel(
                    source_prefix=shard,
                    destination_prefix=os.path.join(args.output, "current"),
                    metadata_prefix=tempdir,
                    num_processes=args.processes,
                )
                processors(
                    debug=args.debug,
                    max_recursion_depth=args.max_recursion_depth,
                    timeout=args.timeout,
                    sample_debug=args.sample_debug,
                )
            except Exception as e:
                print(f"Failed to process shard {shard}: {e}")


if __name__ == "__main__":
    sys.setrecursionlimit(4000)
    mp.set_start_method("spawn")
    args = parser.parse_args()
    print(f"─── ArXiv Robust Pipeline ───")
    print(f"  Input:      {os.path.abspath(args.input)}")
    print(f"  Output:     {os.path.abspath(args.output)}")
    print(f"  Processes:  {args.processes}")
    print(f"  Timeout:    {args.timeout}s per document")
    print(f"  Recursion:  {args.max_recursion_depth}")
    print(f"─────────────────────────────")
    main(args)
