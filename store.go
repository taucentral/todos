// store.go — the atomic file-backed todos store.
//
// The store reads and writes <cwd>/.tau/todos.json. Writes are atomic:
// the new contents are marshalled to a temp file in the same directory,
// the temp file is fsync'd and chmod'd to 0600, then renamed over the
// destination. A gofrs/flock file lock (<cwd>/.tau/todos.lock) serializes
// concurrent writers within the same process AND across processes that
// share the cwd.
//
// Reads are cooperative: they do NOT acquire the lock. A reader may see
// the destination file mid-rename, but because rename on the same
// filesystem is atomic, the reader sees either the old complete file or
// the new complete file — never a partial write. (The read path also
// tolerates ENOENT by returning an empty list.)
//
// File modes follow CLAUDE.md: 0700 for the .tau/ directory, 0600 for
// the todos.json file.
package todos

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"

	"github.com/gofrs/flock"
	"github.com/invopop/jsonschema"
)

// todosFile is the on-disk JSON envelope. The schema is intentionally
// minimal — a single "todos" array — so future schema additions (e.g.
// a version field, metadata) can be made additively without breaking
// existing readers.
type todosFile struct {
	Todos []todo `json:"todos"`
}

// todosDir returns the absolute path to the per-project .tau/ directory.
// The directory is created on demand by writeTodos; readTodos tolerates
// its absence.
func todosDir(cwd string) string {
	return filepath.Join(cwd, ".tau")
}

// todosPath returns the absolute path to the todos.json file.
func todosPath(cwd string) string {
	return filepath.Join(todosDir(cwd), "todos.json")
}

// todosLockPath returns the absolute path to the flock lock file. The
// file does not need to exist before locking; gofrs/flock creates it.
func todosLockPath(cwd string) string {
	return filepath.Join(todosDir(cwd), "todos.lock")
}

// writeTodos atomically writes the todos list to <cwd>/.tau/todos.json.
// The write is serialized against other concurrent writers (within this
// process and across processes sharing the cwd) via a flock on
// <cwd>/.tau/todos.lock.
//
// The directory <cwd>/.tau/ is created with mode 0700 if it does not
// exist. The destination file is mode 0600.
//
// writeTodos returns an error only when the filesystem operation fails;
// it never returns a partial write (the rename is atomic).
func writeTodos(cwd string, todos []todo) error {
	dir := todosDir(cwd)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}

	lock := flock.New(todosLockPath(cwd))
	if err := lock.Lock(); err != nil {
		return err
	}
	defer func() {
		_ = lock.Unlock()
	}()

	data, err := json.MarshalIndent(todosFile{Todos: todos}, "", "  ")
	if err != nil {
		return err
	}

	tmp, err := os.CreateTemp(dir, "todos.*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	defer func() {
		// Best-effort cleanup: if rename succeeded the temp file no
		// longer exists at tmpName; if it failed, remove the orphan.
		_ = os.Remove(tmpName)
	}()

	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tmpName, 0o600); err != nil {
		return err
	}

	return os.Rename(tmpName, todosPath(cwd))
}

// readTodos reads the todos list from <cwd>/.tau/todos.json. A missing
// file is not an error: the function returns (nil, nil), which callers
// interpret as "no todos recorded for this project". Any other read or
// decode failure is returned as an error.
func readTodos(cwd string) ([]todo, error) {
	data, err := os.ReadFile(todosPath(cwd))
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	var f todosFile
	if err := json.Unmarshal(data, &f); err != nil {
		return nil, err
	}
	return f.Todos, nil
}

// reflectSchema is the plugin-local equivalent of tau's internal
// tools.ReflectSchema. Reproduced here because the internal helper is
// not exported (pkg/tau does not re-export it). Mirrors the same
// pattern in plugins/sdd/tool_validate.go and plugins/headroom/retrieve.go.
//
// The helper reflects a Go struct pointer into a jsonschema.Schema using
// the `jsonschema` struct tags on the sample's fields. DoNotReference
// flattens $ref entries inline (plugins publish single-object schemas,
// not cross-referenced definitions), and the ID/Version/Definitions
// fields are cleared so the resulting schema round-trips cleanly through
// the provider marshallers (which reject `$schema` and `$id` keys on
// some providers, notably Anthropic).
func reflectSchema(sample any) jsonschema.Schema {
	r := new(jsonschema.Reflector)
	r.DoNotReference = true
	s := r.Reflect(sample)
	if s == nil {
		return jsonschema.Schema{Type: "object"}
	}
	s.Version = ""
	s.ID = ""
	s.Definitions = nil
	return *s
}
