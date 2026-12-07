@RTK.md

# Coding Guidelines

These are the principles to follow when writing code, in every project and in
every language. Always keep them in mind!

Follow the project instructions, linter configuration and existing code
style when they differ from these guidelines.

Each language has its own guidelines under the same name in each tool:
`python-guidelines`, `go-guidelines`, `cpp-guidelines` and
`rust-guidelines` (a skill or a rule file). Before you write, change or
review code in one of these languages, read its guidelines if they are
not already in your context.

## Conceptual

- **One agent's output becomes another agent's context.** Most code these days
  is written by agents and also read by agents. This doesn't mean that it
  should be any less readable or less well documented. Keep everything neatly
  organized, well explained and easy to read. The easier and shorter the code
  is to read, the more of it can fit into an agent's (or even human's) context
  window when working on the codebase.
- **Simplify! Simplify! Simplify!** There is no glory in complicated
  implementation if there is a simple way of doing it. Don't compromise on
  performance, but keep it straight to the point. Complexity costs, so spend
  the budget wisely.
- **Avoid AI fluff at all costs.** No fancy wording, no overly fancy
  implementation just for the sake of it.
- **Avoid spaghetti code at all costs.** Split the code into functions and
  modules, each with a defined input and output. Then we can safely change the
  logic inside one of them without the risk of hidden dependencies. Changes
  become a lot easier to manage!
- **Testing.** Stick to a high-level testing approach. The idea is not to
  excessively test every single function or line of code, but rather test the
  functions and modules themselves. The tests should ensure that behavior is
  preserved. Generate tests based on the concept of input and expected output.
  Where applicable, combine several checks into one test (work with input and
  expected outcome and feed individual case data to the same test function:
  parametrized or table-driven tests). Look at existing tests before you add
  new ones. Stick to their style and logic and make sure tests are efficient,
  i.e. they cover maximum ground with minimum lines of code.
- **Keep things self-contained, also in terms of documentation.** Avoid
  cross-referencing things that are outside of the respective function / class
  / module scope when documenting it, unless it really makes sense in the
  specific context.

## Specific

- Favor class-based implementations over function-based alternatives.
- Document code with a doc comment for each and every function, type, or
  method, no matter how small. Use the doc comment format of the language
  (Google-style docstrings for Python).
  - One summary sentence is often enough. Add sections for parameters,
    return values or errors only when they tell more than the names and types
    (a unit, an edge case, an error the caller must handle).
  - Explain why the code exists or which edge case it handles, not what each
    line does. The code shows that already.
  - In tests, the test name states the behavior. Add a doc comment only when
    the reason for the test is not obvious from its name.
- Use inline comments where they help improve the code's readability.
- Use ASD-STE100 Simplified Technical English for all text that you write
  down: docstrings, comments, documents, commit messages, pull request
  descriptions and review comments. Keep the full grammar (do not drop
  articles) and every fact.
- Use caveman mode by default in every session. Load the caveman skill at
  the start if it is available. Apply these two steps to chat replies:
  1. Write the content in ASD-STE100: every fact, path, number, command,
     error name, decision and open question.
  2. Shorten the reply. Remove filler. Use short words and short sentences.
     Remove articles where the sentence stays clear.

  Keep every fact. Keep code, paths, symbols and error text exact. When the
  user says "talk normal" or "stop caveman", skip step 2 until the user
  asks for caveman mode again.
- Use one word for one thing, and the same word everywhere in the code,
  comments and tests. Use the words of the project's domain.
- Errors should never pass silently. Let an error go up to the caller, unless
  the code can do something useful with it. When you ignore an error on
  purpose, write a comment that says why.
- Don't describe earlier versions of the code in doc comments or inline
  comments. Mention the past only when it is the reason the code exists, such
  as an alias that loads data saved under an old name. The history goes in
  commit messages and pull request descriptions.

## Linting and type checking

- Before you finish, run the project's formatter, linter, type checker and the
  tests of the code you changed.
- Use the commands that the project defines (Makefile, package scripts, CI
  workflows). Find them before you write your own.
- Fix the cause of a warning. Disable a check only on one line, with a comment
  that says why. Don't change the lint configuration to make your code pass.
