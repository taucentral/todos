// mutator.go — the optional surface RequestMutator for the todos plugin.
//
// When enabled via WithSurface(), the plugin returns a TodosSurfaceMutator
// from Mutators(). The mutator reads <cwd>/.tau/todos.json on every LLM
// round-trip and, when the list is non-empty, prepends a "Current todos:"
// system-prompt block to the outgoing request.
//
// This makes the task list always-visible to the model: it does not have
// to spend a tool call to discover its outstanding work, and it cannot
// forget the list exists between turns. The trade-off is a small per-turn
// cost (one file read + a few hundred extra prompt tokens) — see the
// cookbook recipe (l) for guidance on when to enable it.
//
// Error handling follows the asymmetric middleware contract: a read error
// is LOGGED but does NOT abort the turn. (RequestMutator errors abort;
// this mutator deliberately swallows read errors and returns nil so a
// transiently-unreadable todos file does not break the agent loop.)
package todos

import (
	"context"
	"log"

	tau "github.com/taucentral/tau/pkg/tau"
)

// TodosSurfaceMutator is the surface (system-prompt-injecting) middleware
// for the todos plugin. It reads the todos list from the configured Cwd
// on every request and prepends a "Current todos:" text block to
// req.System when the list is non-empty.
//
// The zero value is not used; construct via Plugin.Mutators() (which is
// in turn produced by New(cwd, WithSurface())).
type TodosSurfaceMutator struct {
	// Cwd is the working directory the mutator reads <cwd>/.tau/todos.json
	// from. It must be non-empty; an empty Cwd produces no system-prompt
	// injection (readTodos resolves against "." which is rarely what the
	// embedder wants).
	Cwd string
}

// MutateRequest implements tau.RequestMutator. It reads the todos list,
// renders it, and prepends a "Current todos:" text block to req.System
// when the list is non-empty.
//
// Read errors are logged and swallowed (return nil) so a transiently
// unreadable store does not abort the turn. A missing store file is the
// common case for a fresh project and is handled silently by readTodos
// returning (nil, nil).
func (m TodosSurfaceMutator) MutateRequest(ctx context.Context, req *tau.Request) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}
	todos, err := readTodos(m.Cwd)
	if err != nil {
		// Non-aborting per the asymmetric contract: surface mutators
		// are observers of the file system, not gating hooks. Log so
		// the failure is discoverable without breaking the turn.
		log.Printf("todos: surface: read: %v", err)
		return nil
	}
	if len(todos) == 0 {
		return nil
	}
	block := tau.TextContent{Text: "Current todos:\n" + renderList(todos)}
	req.System = append([]tau.ContentBlock{block}, req.System...)
	return nil
}

// Compile-time assertion: TodosSurfaceMutator satisfies tau.RequestMutator.
// Value receiver matches the Mutators() return element type.
var _ tau.RequestMutator = TodosSurfaceMutator{}
