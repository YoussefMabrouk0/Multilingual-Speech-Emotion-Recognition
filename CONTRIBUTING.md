# Working on a change

Start from an up-to-date main branch. Create a task branch such as arabic/prepare-metadata, english/audio-features or italian/loader. Stage only the files you intend to change. Review git diff --staged, commit, and push the task branch. Open a pull request and review the changed files before merging. Coordinate edits to shared code. Keep audio, private participant details, local credentials, and model weights out of version control.

These are workflow conventions. GitHub branch rules must be configured separately.
