# Contributing to HandDive

Pull requests from anyone are welcome: new gestures, better tracking, other platforms, docs.

1. Fork the repo and create a branch.
2. Make your change. Keep it focused; one idea per PR.
3. Run `cargo fmt`, `cargo clippy --release -- -D warnings` and `cargo test --release`.
4. Open a pull request against `main` and fill in the template.

Every PR runs the checks in `.github/workflows` (build, tests, lint, secret scan, dependency audit,
CodeQL). For a first-time contributor the maintainer approves the run before it starts, and every merge
needs the maintainer's review. Security problems: please use private reporting, see `SECURITY.md`.

By contributing you agree your work is released under the MIT license.
