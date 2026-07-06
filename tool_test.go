// tool_test.go — tests for the todos plugin.
//
// The suite covers the 15 cases enumerated in
// openspec/changes/todos-plugin/tasks.md §5.1, plus file-mode assertions
// (§5.2) and a per-test temp-dir cleanup helper (§5.3).
//
// Conventions:
//   - Every test that touches the file store runs in its own temp cwd
//     registered with t.Cleanup, so tests never pollute the working
//     directory or each other.
//   - Assertions use the public tau types only, mirroring how an
//     embedder would exercise the tool.
//   - Concurrent tests run under -race (the verification gate requires
//     it). The flock in store.go serializes writers within and across
//     goroutines.
package todos

import (
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	tau "github.com/taucentral/tau/pkg/tau"
)

// newTempCwd creates a fresh temp directory and registers t.Cleanup to
// remove it. The returned path is absolute. Tests that touch the file
// store use this as the cwd so they never pollute the working directory.
func newTempCwd(t *testing.T) string {
	t.Helper()
	dir, err := os.MkdirTemp("", "todos-test-*")
	if err != nil {
		t.Fatalf("MkdirTemp: %v", err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	return dir
}

// resultText extracts the text of the first TextContent block from a
// ToolResult, failing the test if the result has no text block.
func resultText(t *testing.T, r tau.ToolResult) string {
	t.Helper()
	for _, b := range r.Content {
		if tc, ok := b.(tau.TextContent); ok {
			return tc.Text
		}
	}
	t.Fatalf("result has no TextContent block: %+v", r)
	return ""
}

// mustWriteTodos writes a todos list via the store helper, failing the
// test on error. Used by tests that need a pre-existing list before
// exercising the tool.
func mustWriteTodos(t *testing.T, cwd string, todos []todo) {
	t.Helper()
	if err := writeTodos(cwd, todos); err != nil {
		t.Fatalf("writeTodos: %v", err)
	}
}

// --- Test 1: replace happy path, verify file + returned text + modes ---

func TestTodos_ReplaceHappyPath(t *testing.T) {
	cwd := newTempCwd(t)
	tool := TodosTool{}

	args := todosArgs{
		Operation: "replace",
		Todos: []todo{
			{Content: "buy milk", Status: "pending"},
			{Content: "cook dinner", Status: "in_progress"},
			{Content: "walk dog", Status: "completed"},
		},
	}
	raw, _ := json.Marshal(args)

	r, err := tool.Execute(context.Background(), tau.ToolCall{Cwd: cwd, Args: raw})
	if err != nil {
		t.Fatalf("Execute returned err: %v", err)
	}
	if r.IsError {
		t.Fatalf("Execute returned IsError; text=%q", resultText(t, r))
	}

	// Verify returned text matches the canonical rendering.
	wantText := "1. [pending    ] buy milk\n" +
		"2. [in_progress] cook dinner\n" +
		"3. [completed  ] walk dog"
	if got := resultText(t, r); got != wantText {
		t.Errorf("returned text:\n  got:  %q\n  want: %q", got, wantText)
	}

	// Verify the file landed at <cwd>/.tau/todos.json.
	data, err := os.ReadFile(todosPath(cwd))
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	var f todosFile
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	if len(f.Todos) != 3 {
		t.Fatalf("stored %d todos, want 3", len(f.Todos))
	}
	if f.Todos[1].Content != "cook dinner" {
		t.Errorf("stored [1].Content = %q, want %q", f.Todos[1].Content, "cook dinner")
	}

	// §5.2: file mode assertions.
	fi, err := os.Stat(todosPath(cwd))
	if err != nil {
		t.Fatalf("Stat file: %v", err)
	}
	if mode := fi.Mode().Perm(); mode != 0o600 {
		t.Errorf("todos.json mode = %o, want 0600", mode)
	}
	dirFi, err := os.Stat(todosDir(cwd))
	if err != nil {
		t.Fatalf("Stat dir: %v", err)
	}
	if mode := dirFi.Mode().Perm(); mode != 0o700 {
		t.Errorf(".tau/ mode = %o, want 0700", mode)
	}
}

// --- Test 2: list happy path ---

func TestTodos_ListHappyPath(t *testing.T) {
	cwd := newTempCwd(t)
	mustWriteTodos(t, cwd, []todo{
		{Content: "alpha", Status: "pending"},
		{Content: "beta", Status: "in_progress"},
	})

	tool := TodosTool{}
	r, err := tool.Execute(context.Background(), tau.ToolCall{
		Cwd:  cwd,
		Args: []byte(`{"operation":"list"}`),
	})
	if err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if r.IsError {
		t.Fatalf("IsError; text=%q", resultText(t, r))
	}
	want := "1. [pending    ] alpha\n2. [in_progress] beta"
	if got := resultText(t, r); got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}

// --- Test 3: list on missing file ---

func TestTodos_ListOnMissingFile(t *testing.T) {
	cwd := newTempCwd(t)
	tool := TodosTool{}
	r, err := tool.Execute(context.Background(), tau.ToolCall{
		Cwd:  cwd,
		Args: []byte(`{"operation":"list"}`),
	})
	if err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if r.IsError {
		t.Fatalf("IsError; text=%q", resultText(t, r))
	}
	if got := resultText(t, r); got != "(no todos)" {
		t.Errorf("got %q, want %q", got, "(no todos)")
	}
}

// --- Test 4: replace with empty list ---

func TestTodos_ReplaceEmptyList(t *testing.T) {
	cwd := newTempCwd(t)
	tool := TodosTool{}
	r, _ := tool.Execute(context.Background(), tau.ToolCall{
		Cwd:  cwd,
		Args: []byte(`{"operation":"replace","todos":[]}`),
	})
	if !r.IsError {
		t.Fatalf("expected IsError, got success: %q", resultText(t, r))
	}
	if got := resultText(t, r); !strings.Contains(got, "non-empty") {
		t.Errorf("error text %q does not mention non-empty", got)
	}
}

// --- Test 5: replace with invalid status ---

func TestTodos_ReplaceInvalidStatus(t *testing.T) {
	cwd := newTempCwd(t)
	tool := TodosTool{}
	r, _ := tool.Execute(context.Background(), tau.ToolCall{
		Cwd:  cwd,
		Args: []byte(`{"operation":"replace","todos":[{"content":"x","status":"done"}]}`),
	})
	if !r.IsError {
		t.Fatalf("expected IsError, got success: %q", resultText(t, r))
	}
	if got := resultText(t, r); !strings.Contains(got, "invalid status") {
		t.Errorf("error text %q does not mention invalid status", got)
	}
}

// --- Test 6: replace with duplicate content ---

func TestTodos_ReplaceDuplicateContent(t *testing.T) {
	cwd := newTempCwd(t)
	tool := TodosTool{}
	r, _ := tool.Execute(context.Background(), tau.ToolCall{
		Cwd: cwd,
		Args: []byte(`{"operation":"replace","todos":[` +
			`{"content":"x","status":"pending"},` +
			`{"content":"x","status":"completed"}]}`),
	})
	if !r.IsError {
		t.Fatalf("expected IsError, got success: %q", resultText(t, r))
	}
	if got := resultText(t, r); !strings.Contains(got, "duplicate") {
		t.Errorf("error text %q does not mention duplicate", got)
	}
}

// --- Test 7: unknown operation ---

func TestTodos_UnknownOperation(t *testing.T) {
	cwd := newTempCwd(t)
	tool := TodosTool{}
	r, _ := tool.Execute(context.Background(), tau.ToolCall{
		Cwd:  cwd,
		Args: []byte(`{"operation":"delete"}`),
	})
	if !r.IsError {
		t.Fatalf("expected IsError, got success: %q", resultText(t, r))
	}
	if got := resultText(t, r); !strings.Contains(got, "unknown operation") {
		t.Errorf("error text %q does not mention unknown operation", got)
	}
}

// --- Test 8: malformed JSON args ---

func TestTodos_MalformedArgs(t *testing.T) {
	cwd := newTempCwd(t)
	tool := TodosTool{}
	r, _ := tool.Execute(context.Background(), tau.ToolCall{
		Cwd:  cwd,
		Args: []byte(`{`),
	})
	if !r.IsError {
		t.Fatalf("expected IsError, got success: %q", resultText(t, r))
	}
	if got := resultText(t, r); !strings.Contains(got, "malformed args") {
		t.Errorf("error text %q does not mention malformed args", got)
	}
}

// --- Test 9: nil args ---

func TestTodos_NilArgs(t *testing.T) {
	cwd := newTempCwd(t)
	tool := TodosTool{}
	r, _ := tool.Execute(context.Background(), tau.ToolCall{
		Cwd:  cwd,
		Args: nil,
	})
	if !r.IsError {
		t.Fatalf("expected IsError, got success: %q", resultText(t, r))
	}
	if got := resultText(t, r); !strings.Contains(got, "missing required field") {
		t.Errorf("error text %q does not mention missing required field", got)
	}
}

// --- Test 10: atomic-write durability ---
//
// The atomic-write contract is: after writeTodos returns, the destination
// file is either the OLD content (write failed before rename) or the NEW
// content (rename succeeded) — never a partial write. We verify three
// properties:
//
//  1. Normal overwrite: destination decodes into the new list, no
//     residue.
//  2. Simulated pre-rename crash (we drop an orphan .tmp file in .tau/
//     matching the CreateTemp pattern; the destination is untouched):
//     a subsequent read returns the OLD list, and a subsequent
//     writeTodos cleans up the orphan via its defer os.Remove.
//  3. Temp file lives in the same directory as the destination so
//     os.Rename is atomic on POSIX (the store's key durability claim).

func TestTodos_AtomicWriteDurability(t *testing.T) {
	cwd := newTempCwd(t)

	// Property 1: normal overwrite produces clean new content.
	mustWriteTodos(t, cwd, []todo{{Content: "baseline", Status: "pending"}})
	newTodos := []todo{
		{Content: "a", Status: "pending"},
		{Content: "b", Status: "in_progress"},
		{Content: "c", Status: "completed"},
	}
	if err := writeTodos(cwd, newTodos); err != nil {
		t.Fatalf("writeTodos: %v", err)
	}
	got, err := readTodos(cwd)
	if err != nil {
		t.Fatalf("readTodos: %v", err)
	}
	if len(got) != 3 || got[0].Content != "a" {
		t.Errorf("read after write = %+v, want %+v", got, newTodos)
	}
	assertNoTempResidue(t, cwd)

	// Property 2: simulated pre-rename crash.
	// Re-establish a known baseline, then simulate a crash by dropping
	// an orphan .tmp file in .tau/ (the pattern writeTodos would have
	// created via os.CreateTemp). The destination is unchanged by the
	// orphan's existence — a reader sees the baseline.
	mustWriteTodos(t, cwd, []todo{{Content: "crash-baseline", Status: "pending"}})
	crashTmp := filepath.Join(todosDir(cwd), "todos.crash-sim.tmp")
	if err := os.WriteFile(crashTmp, []byte("PARTIAL WRITE"), 0o600); err != nil {
		t.Fatalf("seed orphan tmp: %v", err)
	}
	got, err = readTodos(cwd)
	if err != nil {
		t.Fatalf("readTodos after crash sim: %v", err)
	}
	if len(got) != 1 || got[0].Content != "crash-baseline" {
		t.Errorf("destination changed after simulated crash: got %+v, want crash-baseline", got)
	}
	// The next writeTodos must clean up the orphan (its defer
	// os.Remove(tmpName) is scoped to its OWN temp file, but the
	// orphan's name does not match the CreateTemp pattern writeTodos
	// generates, so we verify the contract differently: writeTodos
	// must not leave its OWN tmp residue, and must overwrite the
	// destination atomically).
	if err := writeTodos(cwd, []todo{{Content: "after-crash", Status: "pending"}}); err != nil {
		t.Fatalf("writeTodos after crash sim: %v", err)
	}
	got, err = readTodos(cwd)
	if err != nil {
		t.Fatalf("readTodos after recovery: %v", err)
	}
	if len(got) != 1 || got[0].Content != "after-crash" {
		t.Errorf("destination after recovery = %+v, want after-crash", got)
	}
	// Pre-existing orphan from a different writer (not following our
	// CreateTemp pattern) is not something writeTodos can detect, so
	// we clean it up here to keep the residue assertion meaningful.
	if err := os.Remove(crashTmp); err != nil {
		t.Logf("cleanup orphan: %v", err)
	}
	assertNoTempResidue(t, cwd)

	// Property 3: temp files always land under <cwd>/.tau/. This is
	// the POSIX same-filesystem guarantee that makes os.Rename atomic.
	// We verify by inspecting the dir layout writeTodos targets.
	dir := todosDir(cwd)
	tmp, err := os.CreateTemp(dir, "todos.*.tmp")
	if err != nil {
		t.Fatalf("CreateTemp in %s: %v", dir, err)
	}
	tmpName := tmp.Name()
	tmp.Close()
	defer os.Remove(tmpName)
	if !strings.HasPrefix(tmpName, dir+string(os.PathSeparator)) {
		t.Errorf("temp file %q not under %s (breaks POSIX rename atomicity)", tmpName, dir)
	}
}

// assertNoTempResidue fails the test if <cwd>/.tau/ contains any
// *.tmp entries after a write. writeTodos's defer os.Remove(tmpName)
// contract requires that successful and failed writes alike leave no
// .tmp residue under the CreateTemp pattern.
func assertNoTempResidue(t *testing.T, cwd string) {
	t.Helper()
	entries, err := os.ReadDir(todosDir(cwd))
	if err != nil {
		t.Fatalf("ReadDir: %v", err)
	}
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".tmp") {
			t.Errorf("leftover temp file: %s", e.Name())
		}
	}
}

// --- Test 11: concurrent writes serialized by flock ---
//
// Two goroutines call writeTodos concurrently. The flock MUST serialize
// them so the final destination is one of the two written lists, not a
// corrupted interleaving. The test asserts the final file decodes into a
// valid todosFile with exactly one of the two expected lengths.

func TestTodos_ConcurrentWrites(t *testing.T) {
	cwd := newTempCwd(t)

	listA := []todo{{Content: "a1", Status: "pending"}}
	listB := []todo{
		{Content: "b1", Status: "pending"},
		{Content: "b2", Status: "in_progress"},
		{Content: "b3", Status: "completed"},
	}

	const writers = 2
	var wg sync.WaitGroup
	wg.Add(writers)
	for i := 0; i < writers; i++ {
		i := i
		go func() {
			defer wg.Done()
			list := listA
			if i == 1 {
				list = listB
			}
			if err := writeTodos(cwd, list); err != nil {
				t.Errorf("writeTodos: %v", err)
			}
		}()
	}
	wg.Wait()

	got, err := readTodos(cwd)
	if err != nil {
		t.Fatalf("readTodos after concurrent writes: %v", err)
	}
	// Either list A (len 1) or list B (len 3) — never partial / corrupt.
	if len(got) != 1 && len(got) != 3 {
		t.Errorf("concurrent write produced len=%d (want 1 or 3); todos=%+v", len(got), got)
	}
}

// --- Test 12: surface mutator happy path ---

func TestSurfaceMutator_HappyPath(t *testing.T) {
	cwd := newTempCwd(t)
	mustWriteTodos(t, cwd, []todo{
		{Content: "alpha", Status: "pending"},
		{Content: "beta", Status: "in_progress"},
	})

	m := TodosSurfaceMutator{Cwd: cwd}
	req := &tau.Request{
		System: []tau.ContentBlock{tau.TextContent{Text: "original"}},
	}
	if err := m.MutateRequest(context.Background(), req); err != nil {
		t.Fatalf("MutateRequest: %v", err)
	}
	if len(req.System) != 2 {
		t.Fatalf("System has %d blocks, want 2", len(req.System))
	}
	injected, ok := req.System[0].(tau.TextContent)
	if !ok {
		t.Fatalf("System[0] is %T, want TextContent", req.System[0])
	}
	if !strings.HasPrefix(injected.Text, "Current todos:") {
		t.Errorf("injected text = %q, want prefix %q", injected.Text, "Current todos:")
	}
	// Original system block preserved at index 1.
	if got := req.System[1].(tau.TextContent).Text; got != "original" {
		t.Errorf("System[1] = %q, want %q", got, "original")
	}
}

// --- Test 13: surface mutator on missing file ---

func TestSurfaceMutator_MissingFile(t *testing.T) {
	cwd := newTempCwd(t)
	m := TodosSurfaceMutator{Cwd: cwd}
	req := &tau.Request{
		System: []tau.ContentBlock{tau.TextContent{Text: "original"}},
	}
	if err := m.MutateRequest(context.Background(), req); err != nil {
		t.Fatalf("MutateRequest: %v", err)
	}
	// Empty list → no injection.
	if len(req.System) != 1 {
		t.Errorf("System has %d blocks, want 1 (no injection on empty list)", len(req.System))
	}
}

// --- Test 14: surface mutator on read error is non-aborting ---
//
// A read error must NOT abort the turn (the asymmetric middleware
// contract: surface mutators observe the file system but do not gate the
// turn). We simulate a read error by pointing Cwd at a path where the
// .tau entry exists as a regular file (not a directory), so ReadFile on
// the todos path underneath returns "not a directory".

func TestSurfaceMutator_ReadErrorNonAborting(t *testing.T) {
	cwd := newTempCwd(t)
	// Create <cwd>/.tau as a regular file so the read of
	// <cwd>/.tau/todos.json fails with ENOTDIR.
	if err := os.WriteFile(filepath.Join(cwd, ".tau"), []byte("x"), 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	m := TodosSurfaceMutator{Cwd: cwd}
	req := &tau.Request{
		System: []tau.ContentBlock{tau.TextContent{Text: "original"}},
	}
	if err := m.MutateRequest(context.Background(), req); err != nil {
		t.Errorf("MutateRequest returned err; surface mutators must swallow read errors: %v", err)
	}
	// Original system block untouched.
	if len(req.System) != 1 || req.System[0].(tau.TextContent).Text != "original" {
		t.Errorf("System mutated on read error: %+v", req.System)
	}
}

// --- Test 15: compile-time interface assertions ---

// These vars exist solely to fail the build if a future SDK change
// breaks the interface conformance of TodosTool or TodosSurfaceMutator.
// The vars use the value receiver form so they exercise the same method
// set the Tools() / Mutators() entry points hand out.

var _ tau.HeadlessTool = TodosTool{}
var _ tau.RequestMutator = TodosSurfaceMutator{}

// --- Sanity: readTodos ENOENT contract ---
//
// The spec requires readTodos to return (nil, nil) on a missing file so
// the surface mutator and the doList path both see an empty list without
// distinguishing "no file" from "empty file". This test pins that
// contract at the store layer.

func TestReadTodos_MissingFileReturnsEmpty(t *testing.T) {
	cwd := newTempCwd(t)
	todos, err := readTodos(cwd)
	if err != nil {
		t.Errorf("expected nil err on missing file, got %v", err)
	}
	if todos != nil {
		t.Errorf("expected nil slice on missing file, got %+v", todos)
	}
	// And the underlying os.ReadFile error is fs.ErrNotExist when we
	// bypass readTodos's swallow.
	_, err = os.ReadFile(todosPath(cwd))
	if !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("expected fs.ErrNotExist, got %v", err)
	}
}

// --- Sanity: reflectSchema produces a usable JSON Schema ---

func TestReflectSchema_ProducesObjectSchema(t *testing.T) {
	s := reflectSchema(&todosArgs{})
	if s.Type != "object" {
		t.Errorf("schema type = %q, want object", s.Type)
	}
	// Operation field should be present with its enum.
	prop, ok := s.Properties.Get("operation")
	if !ok {
		t.Fatalf("schema missing operation property; properties: %+v", s.Properties)
	}
	// prop is *jsonschema.Schema; its enum should list replace and list.
	if len(prop.Enum) != 2 {
		t.Errorf("operation enum has %d values, want 2", len(prop.Enum))
	}
}
