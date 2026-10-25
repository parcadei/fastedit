
## Boundary and repository jobs

Append or prepend text at a file boundary; `--content` accepts a literal, `@path`, or `-` for stdin. JSON/Python append can target the last member, and prepend can follow a Python prologue:

```bash
fastedit append config.json --content @addition.json --as-last-member
fastedit prepend module.py --content - --after-prologue < imports.txt
```

Boundary edits require an existing local model: pass `--model-path PATH` (and optionally `--cache-dir PATH`); the CLI does not download one automatically. Plain-text append streams large inputs (tested at 100 MiB); structured edits above the 8 MiB boundary limit are refused.

For deterministic repository-wide work, create a review-only plan from a version-1 manifest, then apply or manage its job directory:

```json
{
  "version": 1,
  "root": ".",
  "include": ["src/**/*.py"],
  "exclude": ["**/vendor/**"],
  "operations": [{"kind": "literal_replace", "old": "before", "new": "after", "expected_count": 1}]
}
```

```bash
fastedit job plan manifest.json --out jobdir
fastedit job apply jobdir
fastedit job resume jobdir
fastedit job status jobdir
fastedit job cancel jobdir
fastedit job rollback jobdir
```

A job plan is review-only until applied; execution is serial and limited to 8 MiB per file. Each file replacement is atomic, but the job as a whole is not. The journal supports hash-guarded rollback. Jobs can also use `rename_symbol` with `definition_file`, `symbol`, `new_name`, and `expected_total`; this strict refactor operation requires a Python definition file currently. Model-assisted planning explicitly needs `--model-path PATH` and may use `--cache-dir PATH`; a timed-out resident model process is killed.
