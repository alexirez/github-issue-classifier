# Gold-set labeling guide

## Purpose

The gold set is 150 issues from 20 repositories that never appear in training, validation or test. Each issue is labeled blind from its title and body. The labels are used to:

1. estimate how well the maintainers' labels match an independent reading of the issue (accuracy and Cohen's κ), and
2. score the models on issues from projects they have never seen.

Consistency matters more than speed. The same guide is given to every annotator.

## Ground rules

- **Stay blind.** Do not visit the issue on GitHub (the maintainers' labels would influence your decision), and do not look at model predictions.
- **Label what the author reports or asks, not how it was resolved.** A bug report that was later closed as "works as intended" is still a bug report.
- **One label per issue.** If two classes fit, use the tie-break order below.
- **Read the title first, then the body.** Skim long logs and stack traces; they rarely change the label.
- **Use `unclear` sparingly** (expect fewer than 5% of issues): only when, after reading everything, you cannot tell what the author wants, e.g. an unfilled template with a vague title, an empty body with an uninformative title, or text you cannot understand. Unclear issues are excluded from scoring and their count is reported.
- **Do not second-guess.** Use `b` (back) to fix a wrong key press, not to reconsider a decision after seeing later issues.
- **Note doubts** in `data/gold/labeling_notes.txt`, one line each (repo#number and a few words). They feed the error analysis. This is optional.

## The nine classes

Keys in the labeling tool: `1` bug, `2` feature, `3` documentation, `4` question, `5` maintenance, `6` security, `7` performance, `8` dependency, `9` other, `u` unclear.

| Class | Label it when the main ask is... | Typical signs | Examples (invented) |
|---|---|---|---|
| **bug** | Something that should work does not: wrong output, error, crash, hang, regression. There is an actual-versus-expected contrast. | traceback, "expected X but got Y", "worked in 1.2, fails in 1.3" | "Parser crashes on empty input"; "`save()` returns None instead of the path" |
| **feature** | A new capability, option, API or behavior, or an improvement to something that works as designed. Includes proposals and design discussions. | "it would be nice if", "please add", "support for X", RFC | "Add a `--dry-run` flag"; "Proposal: allow async callbacks" |
| **documentation** | Docs, README, docstrings, examples, tutorials or the docs site are missing, wrong, outdated or unclear. | typo in docs, broken doc link, "docs say X but behavior is Y" (see edge cases) | "The install page links to a missing section"; "Add an example for `merge()`" |
| **question** | The author asks how to do something, asks for help or clarification, or asks whether behavior is expected, without claiming it is broken. | "how do I", "is it possible to", "why does", "is this expected?" | "How do I configure two proxies?"; "Is there a way to export to CSV?" |
| **maintenance** | Upkeep with no intended user-visible change: CI, build pipeline, flaky or missing tests, refactoring, cleanup, tech debt, deprecations, release chores, repo infrastructure, linting. | "CI is failing", "flaky test", "refactor", "remove dead code", "release checklist" | "Test `test_upload` fails intermittently on CI"; "Refactor the config loader" |
| **security** | A vulnerability, exploit, CVE, leaked credential, unsafe default or request for security hardening. | "vulnerability", "XSS", "injection", "CVE-", "unsafe by default" | "Path traversal when extracting archives"; "API key printed in debug logs" |
| **performance** | Slowness, high CPU or memory use, latency, speed regressions, or an optimization request. Even if reported as a bug. | "slow", "takes minutes", "memory grows", "5x slower than before" | "Loading 1 GB files takes 10 minutes"; "Memory leak in the worker pool" |
| **dependency** | The main ask is about a third-party package or library version: upgrade, pin, add, remove, or a version conflict. | "bump X to 2.0", "incompatible with numpy 2", "pin Y" | "Update `requests` to the latest release"; "Remove the dependency on `six`" |
| **other** | Not a real issue for the project: spam, advertising, a test post, an off-topic or invalid request, support for a different product, or something clearly out of scope. | "test", promotional links, unrelated project | "asdf"; "Buy followers cheap"; a question about a different tool |

## Tie-break order

First decide what the author mainly wants. If two classes fit equally well, take the one that comes first:

**other > security > dependency > performance > documentation > question > bug > feature > maintenance**

The rule is "most specific class first". This is the same order the rule-based label mapping uses for the maintainers' labels (`label_variants.py`), on purpose: it means disagreements between your labels and the maintainers' come from label noise and different readings of the issue, not from a different tie-break convention.

## Edge cases

- **Bug versus feature.** If the author says it should already work (the docs promise it, it used to work, it is an obvious expectation), it is a bug. If they say it does not exist and want it added, it is a feature.
- **Bug versus question.** If the author clearly states expected and actual behavior, it is a bug. If they ask whether the behavior is expected, or how to do something, it is a question.
- **A crash caused by a dependency version.** If the ask is about the version itself ("bump X", "pin Y"), it is a dependency. If the ask is to fix the crash, it is a bug.
- **Build or install failures.** A failure users hit when installing or compiling the project is a bug. Failures in the repository's own CI, pipeline or infrastructure are maintenance.
- **Docs versus bug.** "The docs are wrong" is documentation. "The docs say X, but the code does Y and the code looks wrong" is a bug.
- **Add or improve tests, typing or linting** with no behavior change: maintenance. **Deprecating or removing** something to clean up: maintenance.
- **Tracking or umbrella issues.** "Tracking issue for feature X" is a feature. A release or version checklist is maintenance.
- **Several intents in one issue** (a bug plus a feature request): label by the main ask in the title or first paragraph. If it is still tied, use the tie-break order.
- **Platform or runtime support** ("support Python 3.13", "add an ARM build"): feature. **A specific third-party package version**: dependency.
- **How to weaken security** ("how do I disable SSL verification?"): question. **Reporting that something is insecure:** security.
- **Empty body:** label from the title alone. If the title is not enough, use `unclear`.
- **Non-English text:** label it if you can understand it, otherwise `unclear`.
- **Title tags** such as `[BUG]` or `feat:` are visible. Treat them as the author's claim, but label from the content if they conflict with it.

## What happens to the labels

- `data/gold/labels_human.csv` (and a second annotator's file) are compared with the maintainers' mapped labels: accuracy, Cohen's κ, and a confusion table.
- The models are scored on the gold set using the human labels, excluding `unclear`.
- The time per issue is recorded by the tool (wall-clock, including breaks), so summarize it with the median.
