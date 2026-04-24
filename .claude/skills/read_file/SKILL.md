---
name: read_file
description: Read the full contents of a UTF-8 text file from the local filesystem.
side_effect: false
command: ["python", "run.py"]
input_schema:
  type: object
  properties:
    path:
      type: string
      description: Absolute or relative path to the file.
  required: [path]
  additionalProperties: false
---

# read_file

Read-only filesystem access. Returns the file contents as text. Errors
are returned on stderr with a non-zero exit code.

Use this when you need to inspect a file the user referenced, or when
a prior step produced a path you need to consume.
