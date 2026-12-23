@RTK.md

# Coding Guidelines

These principles apply to Python development in this repository. Follow the
project instructions, linter configuration, and existing code style when they
differ from these guidelines.

Before you write, change, or review Python code, read the `python-guidelines`
skill if it is not already in your context.

## Conceptual

- **One agent's output becomes another agent's context.** Keep code neatly
  organized, clearly documented, and easy to read. Shorter, clearer code fits
  more context into an agent or human review window.
- **Keep implementations simple.** Choose the simplest design that preserves
  required performance. Avoid unnecessary abstraction and filler wording.
- **Avoid hidden dependencies.** Split code into cohesive modules, classes, and
  functions with explicit inputs and outputs so that each unit can change
  safely in isolation.
- **Testing.** Test the public behavior of modules and components using inputs
  and expected outputs rather than testing private helpers or individual lines.
  Combine related cases with `pytest.mark.parametrize`. Match existing test
  conventions and keep tests concise while covering important behavior.
- **Keep documentation self-contained.** Document each function, class, or
  module within its own scope. Avoid cross-referencing external details unless
  they are necessary to understand the code.

## Specific

- Use classes for stateful components, pipelines, and services. Use plain
  functions for small stateless helpers.
- Write a Google-style docstring for every non-test function, class, and
  method.
  - One summary sentence is often sufficient. Add `Args:`, `Returns:`,
    `Yields:`, or `Raises:` sections only when they provide information beyond
    names and type hints (such as units, edge cases, or errors the caller must
    handle).
  - Explain why the code exists or which edge case it handles, not what each
    line does.
  - In tests, let the test name state the behavior. Add a docstring only when
    the reason for the test is not obvious from its name.
- Use inline comments only where they improve readability.
- Use ASD-STE100 Simplified Technical English with full grammar (do not drop
  articles) for all written artifacts: docstrings, comments, documents, commit
  messages, pull request descriptions, and review comments.
- Use caveman mode by default for chat replies in every session. Load the
  `caveman` skill at the start if it is available. Apply these two steps to
  chat replies only:
  1. Formulate the content in ASD-STE100 with every fact, path, number,
     command, error name, decision, and open question.
  2. Shorten the reply: remove filler, use short words and short sentences, and
     remove articles where the sentence stays clear.

  Preserve every fact and keep code, paths, symbols, and error text exact. This
  rule overrides the `caveman` skill's bullet limits and never applies to code
  comments or other written artifacts. When the user says "talk normal" or
  "stop caveman", skip step 2 until the user requests caveman mode again.
- Use one term for one concept everywhere in code, comments, and tests, using
  the project domain vocabulary.
- Do not let errors pass silently. Let exceptions propagate to the caller
  unless the code can handle them meaningfully. When an exception is ignored
  intentionally, write an inline comment that states why.
- Do not describe earlier versions of the code in docstrings or inline
  comments. Mention past behavior only when it is the reason the code exists,
  such as an alias that loads data saved under an old name. Keep change history
  in commit messages and pull request descriptions.

## Linting and Type Checking

- Before you finish, run the project formatter, linter, type checker, and tests
  for the code you changed.
- Use the commands defined by the project (`pyproject.toml`, scripts, and CI
  workflows) before writing custom commands.
- Fix the root cause of each warning. Disable a check only on a single line
  with an inline comment that explains why. Do not relax lint or type-checker
  configuration to make code pass.
