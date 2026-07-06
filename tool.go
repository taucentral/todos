// tool.go — the `todos` HeadlessTool.
//
// The tool exposes two operations to the model:
//
//   - replace: overwrite the full task list with a new one (after
//     validation). The model is expected to call `list` first, mutate
//     the result in-context, then call `replace` with the new list.
//     Per-item updates are NOT supported by design — the model always
//     sees and writes the whole list, which keeps the schema small and
//     the validation surface tight.
//
//   - list: return the current task list as text. Returns "(no todos)"
//     when the store is empty so the model can distinguish an empty
//     list from an error.
//
// The tool stores its data in <cwd>/.tau/todos.json (atomic write). The
// store is per-project (per-cwd), not per-session, so multiple sessions
// targeting the same working directory share a single task list.
//
// The tool embeds tau.NoRender so it satisfies the full tau.Tool
// interface (render methods are no-ops); this lets the TUI's generic
// fallback render the tool when needed without the plugin having to
// implement render code.
package todos

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/invopop/jsonschema"

	tau "github.com/taucentral/tau/pkg/tau"
)

// TodosTool is the `todos` HeadlessTool. It is stateless; all state lives
// in the per-cwd file store (writeTodos / readTodos). The tool reads its
// cwd from each Execute call's args envelope, which keeps the tool value
// safe to share across sessions with different cwds.
//
// The zero value is ready to use.
type TodosTool struct {
	tau.NoRender
}

// todosArgs is the parameter schema for the `todos` tool, reflected into
// JSON Schema for the model. The `operation` field selects between
// `replace` and `list`; the `todos` field is required for `replace` and
// ignored for `list`.
type todosArgs struct {
	Operation string `json:"operation" jsonschema:"description=The operation to perform. One of \"replace\" or \"list\".,minLength=1,enum=replace,enum=list"`
	Todos     []todo `json:"todos,omitempty" jsonschema:"description=The full task list to write. Required for operation \"replace\"; ignored for \"list\". The list MUST NOT be empty and each entry MUST have a non-empty content and a status in {pending, in_progress, completed}. Duplicate content values are rejected."`
}

// todo is a single task entry. Status is constrained to the three
// canonical values via the JSON Schema enum tag; the Execute path
// re-validates defensively so a hand-edited file (or a model that
// ignores the schema) cannot introduce an invalid status.
type todo struct {
	Content string `json:"content" jsonschema:"description=The task description.,minLength=1"`
	Status  string `json:"status" jsonschema:"description=The task status.,enum=pending,enum=in_progress,enum=completed"`
}

// validStatus is the allow-list used by the defensive re-validation in
// doReplace. Kept in sync with the enum tags on todo.Status.
var validStatus = map[string]bool{
	"pending":     true,
	"in_progress": true,
	"completed":   true,
}

// Name returns the tool's identifier. The agent runtime dispatches tool
// calls by matching this name against the `name` field of the ToolUse
// block produced by the model.
func (t TodosTool) Name() string { return "todos" }

// Description returns natural-language help shown to the model. The
// description documents both operations, the three valid statuses, and
// the per-project storage location so the model can use the tool
// correctly without further prompting.
func (t TodosTool) Description() string {
	return `Track a per-project task list that persists across turns.

Operations:
  - replace: overwrite the full task list with a new one. Always call
    "list" first, mutate the result, then call "replace" with the new
    list. The list MUST NOT be empty.
  - list: return the current task list as text. Returns "(no todos)"
    when the list is empty.

Status values (use exactly one):
  - pending
  - in_progress
  - completed

Storage: the list is written to <cwd>/.tau/todos.json and is shared by
every session targeting the same working directory. Add .tau/ to
.gitignore if you do not want the list committed.`
}

// Parameters returns the JSON Schema for the tool's args, reflected
// from todosArgs. Marshals to valid JSON Schema draft 2020-12.
func (t TodosTool) Parameters() jsonschema.Schema {
	return reflectSchema(&todosArgs{})
}

// Execute parses call.Args, dispatches on args.Operation, and returns a
// tau.ToolResult. Application-level failures (missing field, invalid
// status, malformed args) are returned as ToolResult.IsError rather
// than as a Go error; the only non-nil Go error Execute returns is
// ctx.Err() when the context was cancelled before dispatch.
//
// The Execute shape mirrors the SDD plugin's validate_change tool
// (plugins/sdd/tool_validate.go:89): early ctx check, nil-args check
// returning NewErrorResult, json.Unmarshal, then the operation switch.
func (t TodosTool) Execute(ctx context.Context, call tau.ToolCall) (tau.ToolResult, error) {
	if ctx.Err() != nil {
		return tau.ToolResult{}, ctx.Err()
	}

	if len(call.Args) == 0 {
		return tau.NewErrorResult(`todos: missing required field "operation"`), nil
	}

	var args todosArgs
	if err := json.Unmarshal(call.Args, &args); err != nil {
		return tau.NewErrorResult(fmt.Sprintf("todos: malformed args: %v", err)), nil
	}

	if args.Operation == "" {
		return tau.NewErrorResult(`todos: missing required field "operation"`), nil
	}

	// The cwd for the file store travels on the ToolCall itself
	// (set by the agent loop from the session's cwd). When absent
	// (e.g. a unit test that constructs a ToolCall by hand), fall
	// back to the process cwd.
	cwd := call.Cwd
	if cwd == "" {
		cwd = "."
	}

	switch args.Operation {
	case "replace":
		return t.doReplace(ctx, cwd, args.Todos)
	case "list":
		return t.doList(ctx, cwd)
	default:
		return tau.NewErrorResult(fmt.Sprintf(
			`todos: unknown operation %q (allowed: "replace", "list")`, args.Operation)), nil
	}
}

// doReplace validates the incoming list and writes it. Validation rules:
//   - the list MUST NOT be empty;
//   - each entry MUST have non-empty Content;
//   - each entry's Status MUST be one of {pending, in_progress, completed};
//   - duplicate Content values are rejected (the model should treat the
//     list as a set of distinct tasks).
//
// On success the new list is written atomically via writeTodos and the
// rendered text is returned to the model.
func (t TodosTool) doReplace(ctx context.Context, cwd string, todos []todo) (tau.ToolResult, error) {
	if ctx.Err() != nil {
		return tau.ToolResult{}, ctx.Err()
	}
	if len(todos) == 0 {
		return tau.NewErrorResult("todos: replace requires a non-empty todos list"), nil
	}
	seen := make(map[string]bool, len(todos))
	for i, td := range todos {
		if strings.TrimSpace(td.Content) == "" {
			return tau.NewErrorResult(fmt.Sprintf("todos: entry %d has empty content", i)), nil
		}
		if !validStatus[td.Status] {
			return tau.NewErrorResult(fmt.Sprintf(
				"todos: entry %d has invalid status %q (allowed: pending, in_progress, completed)", i, td.Status)), nil
		}
		if seen[td.Content] {
			return tau.NewErrorResult(fmt.Sprintf(
				"todos: duplicate content %q", td.Content)), nil
		}
		seen[td.Content] = true
	}
	if err := writeTodos(cwd, todos); err != nil {
		return tau.NewErrorResult(fmt.Sprintf("todos: write: %v", err)), nil
	}
	return tau.NewTextResult(renderList(todos)), nil
}

// doList reads the current list and renders it. A missing store file
// returns "(no todos)"; any other read error is surfaced as IsError.
func (t TodosTool) doList(ctx context.Context, cwd string) (tau.ToolResult, error) {
	if ctx.Err() != nil {
		return tau.ToolResult{}, ctx.Err()
	}
	todos, err := readTodos(cwd)
	if err != nil {
		return tau.NewErrorResult(fmt.Sprintf("todos: read: %v", err)), nil
	}
	if len(todos) == 0 {
		return tau.NewTextResult("(no todos)"), nil
	}
	return tau.NewTextResult(renderList(todos)), nil
}

// renderList produces the canonical text rendering of a todos slice.
// The format is a numbered list with a status marker:
//
//	1. [pending]     Buy milk
//	2. [in_progress] Cook dinner
//	3. [completed]   Walk the dog
//
// The format is deterministic so tests can diff against expected
// strings, and so the model can rely on the layout when parsing a prior
// `list` result to construct the next `replace` call.
func renderList(todos []todo) string {
	var b strings.Builder
	for i, td := range todos {
		status := td.Status
		// Pad the status marker to a fixed column width so the
		// content column aligns regardless of which of the three
		// statuses an entry uses. The longest status is
		// "in_progress" (11 chars).
		const statusCol = 11
		if len(status) < statusCol {
			status += strings.Repeat(" ", statusCol-len(status))
		}
		fmt.Fprintf(&b, "%d. [%s] %s\n", i+1, status, td.Content)
	}
	return strings.TrimRight(b.String(), "\n")
}

// Compile-time assertion: TodosTool satisfies tau.HeadlessTool. If a
// future change to HeadlessTool adds a method, this line fails the
// build. Value receiver matches the Tools() return element type.
var _ tau.HeadlessTool = TodosTool{}
