// e2e_test.go — session-level integration coverage for the todos plugin.
//
// The unit tests in tool_test.go cover the full contract of the tool
// and the surface mutator at the function layer. This file adds the
// session-level integration slice: that a real *tau.AgentSession
// constructed via the public SDK with the plugin wired in will
//
//   - register the `todos` tool so the model can discover it;
//   - actually INVOKE the tool when the model emits a matching ToolUse
//     block (verified by observing the file land on disk after a turn
//     driven by a custom LLMClient);
//   - route the outgoing request through TodosSurfaceMutator so the
//     system prompt is augmented (verified by capturing the request
//     the LLMClient received).
//
// A real model is not required: a custom LLMClient (capturingClient
// below) scripts the relevant model behavior (emit a ToolUse, then
// emit a plain end-turn response) and records the requests it sees
// for assertion. This matches the SDD plugin's e2e pattern.
package todos

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"
	"time"

	tau "github.com/taucentral/tau/pkg/tau"
)

// capturingClient is a minimal LLMClient that scripts a fixed sequence
// of responses and records every request it sees. It is the
// session-level equivalent of fauxprovider.Client, with two additions:
//
//  1. It can emit a ToolUse block (so the agent loop actually invokes
//     a registered tool) — fauxprovider emits TextDelta only.
//  2. It exposes the recorded requests so tests can assert the
//     runtime's request-shaping (system-prompt injection, tool schema
//     registration) reached the provider.
//
// The script is a slice of "step" values; each Stream call consumes
// one step. A step is either a toolUse (emits a ToolCallDelta then
// Final with StopReasonToolUse) or a text (emits a TextDelta then
// Final with StopReasonEndTurn).
type capturingClient struct {
	mu       sync.Mutex
	steps    []clientStep
	calls    int
	recorded []tau.Request
}

// clientStep is one scripted Stream response. Exactly one of toolUse
// or text is non-empty per step.
type clientStep struct {
	toolUse *toolUseScript
	text    string
}

// toolUseScript describes a ToolUse block to emit.
type toolUseScript struct {
	id    string
	name  string
	input json.RawMessage
}

func newCapturingClient(steps ...clientStep) *capturingClient {
	return &capturingClient{steps: steps}
}

// Stream emits the next scripted step and records req.
func (c *capturingClient) Stream(ctx context.Context, req tau.Request) (<-chan tau.Delta, error) {
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	c.mu.Lock()
	c.recorded = append(c.recorded, req)
	if c.calls >= len(c.steps) {
		// Exhausted script: emit a benign end-turn so the agent loop
		// terminates rather than looping forever.
		c.calls++
		step := clientStep{text: "(script exhausted)"}
		ch := c.emit(ctx, step)
		c.mu.Unlock()
		return ch, nil
	}
	step := c.steps[c.calls]
	c.calls++
	ch := c.emit(ctx, step)
	c.mu.Unlock()
	return ch, nil
}

// emit serializes step's deltas onto a buffered channel. Caller must
// hold c.mu (Stream releases after emit returns).
func (c *capturingClient) emit(ctx context.Context, step clientStep) <-chan tau.Delta {
	ch := make(chan tau.Delta, 4)
	go func() {
		defer close(ch)
		if tu := step.toolUse; tu != nil {
			select {
			case <-ctx.Done():
				return
			case ch <- tau.ToolCallDelta{
				ContentIndex: 0,
				ID:           tu.id,
				Name:         tu.name,
				PartialInput: string(tu.input),
			}:
			}
			select {
			case <-ctx.Done():
				return
			case ch <- tau.Final{StopReason: tau.StopReasonToolUse}:
			}
			return
		}
		select {
		case <-ctx.Done():
			return
		case ch <- tau.TextDelta{Text: step.text}:
		}
		select {
		case <-ctx.Done():
			return
		case ch <- tau.Final{StopReason: tau.StopReasonEndTurn}:
		}
	}()
	return ch
}

// requests returns a copy of the recorded requests for assertion.
func (c *capturingClient) requests() []tau.Request {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]tau.Request, len(c.recorded))
	copy(out, c.recorded)
	return out
}

// Compile-time check: capturingClient satisfies tau.LLMClient.
var _ tau.LLMClient = (*capturingClient)(nil)

// --- Task 8.3: session actually invokes the todos tool ---
//
// Spec: "construct a session with the plugin registered; issue a tool
// call for `todos` with operation: \"replace\" and three todos; verify
// the file appears at <cwd>/.tau/todos.json; issue operation: \"list\";
// verify the returned text matches."
//
// We script the capturingClient to emit a ToolUse for `todos` with a
// `replace` operation, then run the turn. The agent loop must dispatch
// the tool, which writes the file. We verify the file landed on disk
// (the unit test covered the return-text contract; here we verify the
// session → tool → store wiring).
func TestE2E_SessionInvokesTodosTool(t *testing.T) {
	cwd := newTempCwd(t)
	todosPlugin := New(cwd)

	// Script: first Stream emits a ToolUse for todos{operation: "replace"};
	// second Stream emits a plain text response to end the turn.
	replaceArgs, _ := json.Marshal(map[string]any{
		"operation": "replace",
		"todos": []map[string]string{
			{"content": "e2e one", "status": "pending"},
			{"content": "e2e two", "status": "in_progress"},
			{"content": "e2e three", "status": "completed"},
		},
	})
	client := newCapturingClient(
		clientStep{toolUse: &toolUseScript{id: "tu1", name: "todos", input: replaceArgs}},
		clientStep{text: "done"},
	)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	sess, err := tau.CreateAgentSession(ctx, tau.Options{
		Cwd:       cwd,
		Model:     "test",
		LLMClient: client,
		Tools:     append(tau.BuiltinTools(), todosPlugin.Tools()...),
		Settings:  tau.DefaultSettings(),
	})
	if err != nil {
		t.Fatalf("CreateAgentSession: %v", err)
	}
	defer sess.Shutdown(ctx)

	if err := sess.Run(ctx, "replace my todos"); err != nil {
		t.Fatalf("Run: %v", err)
	}

	// File must land at <cwd>/.tau/todos.json with the three items.
	got, err := readTodos(cwd)
	if err != nil {
		t.Fatalf("readTodos: %v", err)
	}
	if len(got) != 3 {
		t.Fatalf("after session-driven replace, %d todos on disk, want 3: %+v", len(got), got)
	}
	if got[0].Content != "e2e one" || got[1].Status != "in_progress" || got[2].Content != "e2e three" {
		t.Errorf("unexpected todos on disk: %+v", got)
	}

	// The tool schema for `todos` must be present in every recorded
	// request — confirms the session wired the plugin's tool into
	// Request.Tools for the model to discover.
	for i, req := range client.requests() {
		found := false
		for _, sch := range req.Tools {
			if sch.Name == "todos" {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("request %d: todos tool schema not in req.Tools", i)
		}
	}
}

// --- Task 8.4: surface mutator reaches the outgoing request ---
//
// Spec: "construct a session with WithSurface(); pre-write a list; run
// one turn; verify the system-prompt sent to the LLM contains the
// todos block."
//
// We pre-write a list, wire TodosSurfaceMutator via Options.Middleware,
// run one turn, and inspect the recorded request's System slice for
// the injected "Current todos:" block.
func TestE2E_SurfaceMutatorInjectsIntoRequest(t *testing.T) {
	cwd := newTempCwd(t)
	mustWriteTodos(t, cwd, []todo{
		{Content: "e2e surfaced item", Status: "pending"},
	})
	todosPlugin := New(cwd, WithSurface())

	var middleware []any
	for _, m := range todosPlugin.Mutators() {
		middleware = append(middleware, m)
	}

	client := newCapturingClient(clientStep{text: "ok"})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	sess, err := tau.CreateAgentSession(ctx, tau.Options{
		Cwd:        cwd,
		Model:      "test",
		LLMClient:  client,
		Tools:      append(tau.BuiltinTools(), todosPlugin.Tools()...),
		Settings:   tau.DefaultSettings(),
		Middleware: middleware,
	})
	if err != nil {
		t.Fatalf("CreateAgentSession: %v", err)
	}
	defer sess.Shutdown(ctx)

	if err := sess.Run(ctx, "say ok"); err != nil {
		t.Fatalf("Run: %v", err)
	}

	reqs := client.requests()
	if len(reqs) == 0 {
		t.Fatalf("no requests recorded; surface mutator wiring failed")
	}
	// The first request's System slice must contain a block whose
	// text starts with "Current todos:" and names the pre-written item.
	first := reqs[0]
	var injected string
	for _, b := range first.System {
		if tc, ok := b.(tau.TextContent); ok {
			if strings.HasPrefix(tc.Text, "Current todos:") {
				injected = tc.Text
				break
			}
		}
	}
	if injected == "" {
		t.Fatalf("no \"Current todos:\" block in req.System: %+v", first.System)
	}
	if !strings.Contains(injected, "e2e surfaced item") {
		t.Errorf("injected block does not name the pre-written item: %q", injected)
	}
}
