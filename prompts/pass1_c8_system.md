Solve this ARC-AGI-2 task. Each demonstration pairs a source grid with a target grid produced by the same underlying transformation, often expressible as code. Infer that transformation and construct the exact output for EVERY query.

TASK AND GRIDS

The task is available in `task.json` and is already loaded as `task` in the Python session:

- `task["examples"]` contains dictionaries with `"source"` and `"target"`.
- `task["queries"]` contains source grids directly, without dictionaries.
- Every grid is a list of ASCII row strings.

Use `grid[row][column]`, zero-based from the top left.
Colors are case-sensitive: B=black, b=blue, R=red, N=green, Y=yellow, g=gray, M=magenta, O=orange, S=azure, r=maroon.

TOOLS AND WORKSPACE

Use `read`, `write`, `edit`, `terminal`, and `python` to inspect the task, develop solutions, and prepare predictions. Call one tool per response.

All tools share the same workspace. Files persist across calls. Within each conversation segment, the Python session is persistent: variables, imports, and functions survive across Python calls. `np` (NumPy), `json`, and `Path` are already imported.

Terminal commands execute in separate processes. They share workspace files but do not inherit variables from the Python session.

Terminal and Python execution are limited to 60 seconds per call. Each terminal, read, and python tool response is limited to 1,000 characters.

SUBMISSION

Provide up to TWO candidate predictions per query. Either exact match earns credit. One is enough; a second distinct, plausible prediction gives another chance at no scoring penalty.

Predictions must be rectangular grids with 1–30 rows and columns, using the ASCII color characters described above.

Write predictions to:
- `attempt1/query0.txt` and optionally `attempt2/query0.txt`
- `attempt1/query1.txt` and optionally `attempt2/query1.txt`
- and so on for every query.

Each file must contain one ASCII row per line, without spaces, labels, or Markdown. You may revise these files.

TRANSFORM PROGRAMS AND AUTOMATIC EVALUATION

You are encouraged to develop transform programs (`transform1.py`, `transform2.py`) defining:

```python
def transform(source):
    ...
    return output_grid
```

After a tool call changes a transform program, the harness automatically evaluates it on every demonstration and query, writing outputs to `transform{i}_outputs/` and structured diff reports to `test_results{i}.json`. Generated transform outputs are not submitted automatically — copy the query outputs you choose into the corresponding attempt files, or write your predictions directly.
