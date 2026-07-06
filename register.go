// register.go — the todos plugin entry points.
//
// The todos plugin exposes a HeadlessTool (`todos`) that lets the model
// track its task list durably across turns, plus an optional surface
// RequestMutator that injects the current list into every outgoing
// system prompt so the model always sees its outstanding todos without
// having to call the tool first.
//
// The plugin is constructed via functional options so embedders can opt
// into the surface mutator without changing the tool-only call site:
//
//	todosPlugin := todos.New(cwd)                       // tool only
//	todosPlugin := todos.New(cwd, todos.WithSurface())  // tool + surface mutator
//
// The returned Plugin is then wired into tau.Options by the embedder:
//
//	opts.Tools = append(tau.BuiltinTools(), todosPlugin.Tools()...)
//	for _, m := range todosPlugin.Mutators() {
//	    opts.Middleware = append(opts.Middleware, m)
//	}
//
// Note: the Plugin itself does NOT satisfy any middleware interface, so
// it must not be appended directly to opts.Middleware — only the values
// returned by Mutators() are valid middleware elements. See
// docs/sdk/cookbook.md recipe (l) for the full pattern.
package todos

import (
	tau "github.com/taucentral/tau/pkg/tau"
)

// Plugin is the handle returned by New. It carries the configuration
// the tool and (optionally) the surface mutator need at request time.
// The zero value is not used directly; construct via New.
type Plugin struct {
	cwd    string
	surface bool
}

// Option configures a Plugin at construction time.
type Option func(*Plugin)

// WithSurface enables the surface RequestMutator. When set, Plugin.Mutators
// returns a non-nil slice; otherwise it returns nil and the plugin is
// tool-only.
func WithSurface() Option {
	return func(p *Plugin) { p.surface = true }
}

// New returns a Plugin configured with the given working directory and
// options. cwd is the per-project root the tool writes
// `<cwd>/.tau/todos.json` under; it must be non-empty.
//
// Each call returns a fresh, independent Plugin; calling New twice yields
// two plugins with no shared state.
func New(cwd string, opts ...Option) *Plugin {
	p := &Plugin{cwd: cwd}
	for _, o := range opts {
		if o != nil {
			o(p)
		}
	}
	return p
}

// Tools returns the plugin's headless tools. The slice always contains
// exactly one element: the `todos` tool. The embedder passes the returned
// slice (typically appended to tau.BuiltinTools()) into tau.Options.Tools.
//
// Each call returns a fresh TodosTool value.
func (p *Plugin) Tools() []tau.HeadlessTool {
	return []tau.HeadlessTool{TodosTool{}}
}

// Mutators returns the plugin's request mutators, or nil when the surface
// option was not enabled. The embedder passes the returned slice into
// tau.Options.Middleware (which accepts []any).
//
// When non-nil, the slice contains exactly one element: a
// TodosSurfaceMutator bound to the plugin's cwd.
func (p *Plugin) Mutators() []tau.RequestMutator {
	if !p.surface {
		return nil
	}
	return []tau.RequestMutator{TodosSurfaceMutator{Cwd: p.cwd}}
}

// Compile-time assertion: *Plugin is not a middleware type itself; the
// embedder selects Tools() and Mutators() and wires them into tau.Options
// separately. This keeps the surface mutator opt-in.
var _ = (*Plugin)(nil)
