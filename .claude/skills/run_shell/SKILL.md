---
name: run_shell
description: Execute a shell command and return its combined stdout/stderr. Use for filesystem listings, git commands, running tests, etc.
side_effect: true
command: ["python", "run.py"]
input_schema:
  type: object
  properties:
    command:
      type: string
      description: Shell command to execute.
    cwd:
      type: string
      description: Optional working directory. Defaults to the agent's cwd.
  required: [command]
  additionalProperties: false
---

# run_shell

Mutating capability — will be gated by the human-approval permission
layer (Task 03). Until then, every call runs unattended; keep commands
minimal and read-only where possible.

The result includes both stdout and stderr plus a trailing exit-code
marker if the command failed.
