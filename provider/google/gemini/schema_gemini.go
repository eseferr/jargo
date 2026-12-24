package gemini

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"net/url"
	"slices"
	"strconv"
	"strings"
)

// The JSON Schema keywords the adaptation reads.
const (
	schemaKeyEnum       = "enum"
	schemaKeyProperties = "properties"
	schemaKeyAnyOf      = "anyOf"
	schemaKeyOneOf      = "oneOf"
	schemaKeyRef        = "$ref"
	schemaKeyExample    = "example"
	schemaTypeNull      = "null"
)

// geminiSchemaKey reports whether Gemini's schema object has a field for key.
// Only these keys are accepted in its function declarations: its request bodies
// are read as protocol buffer JSON, which refuses any field it has no name for,
// so a single other keyword anywhere in a tool's parameters fails the whole
// request: on the Live API the session setup, and with it the call.
func geminiSchemaKey(key string) bool {
	switch key {
	case keyType, "format", "title", "description", "nullable", schemaKeyEnum, "items", schemaKeyProperties,
		"required", "propertyOrdering", schemaKeyAnyOf, "minimum", "maximum", "minItems", "maxItems",
		"minLength", "maxLength", "minProperties", "maxProperties", "pattern", schemaKeyExample, "default":
		return true
	}
	return false
}

// schemaDataKey reports whether key holds a value rather than a schema: it is
// kept as written, and a key inside it is never read as a keyword.
func schemaDataKey(key string) bool {
	switch key {
	case schemaKeyEnum, "const", "default", schemaKeyExample, "examples":
		return true
	}
	return false
}

// geminiParameters returns the tool's JSON-Schema parameters adapted to what
// Gemini accepts, recording each kind of adaptation made in notes. On a parse
// error the raw schema passes through unchanged.
func geminiParameters(raw json.RawMessage, notes map[string]bool) any {
	if len(raw) == 0 {
		return nil
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var schema map[string]any
	if dec.Decode(&schema) != nil {
		return raw
	}
	return adaptSchema(inlineRefs(schema, schema, nil, notes), notes)
}

// inlineRefs replaces every local $ref in node with the schema it points at, so
// the result needs neither $ref nor the $defs (or definitions) it pointed into,
// neither of which Gemini has a field for.
//
// A reference is a JSON Pointer into root (#/$defs/Name, #/definitions/Name, or
// any other path); the keys written beside it are kept and win over the
// target's. A reference met again inside its own target is recursive: Gemini
// cannot express it, so it is cut to a plain object there. A reference that does
// not resolve inside the schema (a remote one, an anchor, a missing path) is
// dropped, its siblings kept. path holds the references being inlined.
func inlineRefs(node any, root map[string]any, path []string, notes map[string]bool) any {
	switch v := node.(type) {
	case []any:
		out := make([]any, len(v))
		for i, item := range v {
			out[i] = inlineRefs(item, root, path, notes)
		}
		return out
	case map[string]any:
		out := inlineRefsIn(v, root, path, notes)
		if ref, isRef := v[schemaKeyRef].(string); isRef {
			return inlineRef(ref, out, root, path, notes)
		}
		return out
	default:
		return node
	}
}

// inlineRefsIn inlines the references inside the schema obj, its own $ref and
// definitions left out.
func inlineRefsIn(obj, root map[string]any, path []string, notes map[string]bool) map[string]any {
	out := make(map[string]any, len(obj))
	for key, value := range obj {
		dict, isDict := value.(map[string]any)
		switch {
		case key == schemaKeyRef || key == "$defs" || key == "definitions":
		case schemaDataKey(key):
			out[key] = value
		case key == schemaKeyProperties && isDict:
			// Keys here name the tool's parameters, so a parameter called $ref
			// is a parameter like any other.
			props := make(map[string]any, len(dict))
			for name, prop := range dict {
				props[name] = inlineRefs(prop, root, path, notes)
			}
			out[key] = props
		default:
			out[key] = inlineRefs(value, root, path, notes)
		}
	}
	return out
}

// inlineRef returns the schema siblings with the target of its reference ref
// beneath them.
func inlineRef(ref string, siblings, root map[string]any, path []string, notes map[string]bool) map[string]any {
	if slices.Contains(path, ref) {
		notes["cut a recursive '$ref' to an object"] = true
		return withDefaults(siblings, map[string]any{keyType: "object"})
	}
	target, ok := jsonPointer(root, ref)
	if !ok {
		notes["dropped a '$ref' that does not resolve in the schema: "+ref] = true
		return siblings
	}
	notes["inlined '$ref' definitions"] = true
	resolved, ok := inlineRefs(target, root, append(slices.Clip(path), ref), notes).(map[string]any)
	if !ok {
		return siblings
	}
	return withDefaults(siblings, resolved)
}

// jsonPointer returns the value a local reference (#, or # and a JSON Pointer
// as RFC 6901 writes it in a URI fragment) points at in root.
func jsonPointer(root map[string]any, ref string) (any, bool) {
	fragment, ok := strings.CutPrefix(ref, "#")
	if !ok {
		return nil, false
	}
	if fragment == "" {
		return root, true
	}
	if !strings.HasPrefix(fragment, "/") {
		return nil, false
	}
	var cur any = root
	for token := range strings.SplitSeq(fragment[1:], "/") {
		if unescaped, err := url.PathUnescape(token); err == nil {
			token = unescaped
		}
		token = strings.ReplaceAll(strings.ReplaceAll(token, "~1", "/"), "~0", "~")
		if cur, ok = pointerStep(cur, token); !ok {
			return nil, false
		}
	}
	return cur, true
}

// pointerStep returns the member token names in cur.
func pointerStep(cur any, token string) (any, bool) {
	switch c := cur.(type) {
	case map[string]any:
		v, ok := c[token]
		return v, ok
	case []any:
		i, err := strconv.Atoi(token)
		if err != nil || i < 0 || i >= len(c) {
			return nil, false
		}
		return c[i], true
	default:
		return nil, false
	}
}

// withDefaults returns obj with each key of defaults it does not set itself.
func withDefaults(obj, defaults map[string]any) map[string]any {
	out := maps.Clone(defaults)
	maps.Copy(out, obj)
	return out
}

// adaptSchema recursively adapts a JSON schema, its references already inlined,
// to the subset Gemini accepts.
//
// Tool schemas are JSON Schema, but Gemini takes only a limited subset of it
// (its schema object follows OpenAPI 3.0's, which predates JSON Schema
// alignment) and refuses anything outside that subset. The adaptations:
//
//   - Keys it has no field for are dropped: additionalProperties, the x-
//     prefixed vendor extensions (such as the x-mcp-header an MCP server may
//     attach to its tool properties), $schema, deprecated, readOnly, allOf and
//     the rest of JSON Schema it does not take.
//   - null, as a member of a union type, a {"type": "null"} member of anyOf or
//     a null enum member, becomes nullable.
//   - A union type (a list of types) becomes the equivalent anyOf, oneOf
//     becomes anyOf, and a union or anyOf left with a single member is that
//     member.
//   - enum members must be strings, so an enum holding other values is dropped
//     and its constraint lost; a string const becomes an enum of one.
//   - The first of examples becomes the example.
//
// notes collects one description per kind of adaptation applied.
func adaptSchema(schema any, notes map[string]bool) any {
	obj, ok := schema.(map[string]any)
	if !ok {
		return schema
	}
	a := &schemaAdapter{obj: obj, result: make(map[string]any, len(obj)), notes: notes}
	for _, key := range slices.Sorted(maps.Keys(obj)) {
		a.adaptKey(key, obj[key])
	}
	return a.done()
}

// schemaAdapter adapts one schema object: the object as written,
// what has been adapted of it so far, and what its keys said of null and of the
// alternatives it allows.
type schemaAdapter struct {
	obj, result   map[string]any
	notes         map[string]bool
	nullable      bool
	unionAnyOf    []any // the members of a union type
	explicitAnyOf []any // the members of anyOf or oneOf
}

// adaptKey adapts one key of the object.
func (a *schemaAdapter) adaptKey(key string, value any) {
	if a.adaptKeyword(key, value) {
		return
	}
	dict, isDict := value.(map[string]any)
	list, isList := value.([]any)
	switch {
	case !geminiSchemaKey(key):
		a.notes[fmt.Sprintf("dropped unsupported key '%s'", key)] = true
	case schemaDataKey(key):
		a.result[key] = value
	case isDict:
		a.result[key] = adaptSchema(dict, a.notes)
	case isList:
		a.result[key] = adaptEach(list, a.notes)
	default:
		a.result[key] = value
	}
}

// adaptKeyword adapts key when it is one of the keywords Gemini takes otherwise
// or not as written, and reports whether it was.
func (a *schemaAdapter) adaptKeyword(key string, value any) bool {
	dict, isDict := value.(map[string]any)
	list, isList := value.([]any)
	switch key {
	case schemaKeyProperties:
		a.adaptProperties(dict)
		return isDict
	case keyType:
		a.adaptType(value)
	case schemaKeyAnyOf, schemaKeyOneOf:
		a.adaptAnyOf(key, list)
		return isList
	case schemaKeyEnum:
		a.adaptEnum(list)
		return isList
	case "const":
		a.adaptConst(value)
	case "examples":
		if a.obj[schemaKeyExample] == nil && len(list) > 0 {
			a.notes["took the first of 'examples' as the 'example'"] = true
			a.result[schemaKeyExample] = list[0]
		}
		return isList
	default:
		return false
	}
	return true
}

// adaptProperties adapts the schemas of the properties. Keys here name the
// tool's parameters rather than schema keywords, so every key is kept.
func (a *schemaAdapter) adaptProperties(props map[string]any) {
	if props == nil {
		return
	}
	out := make(map[string]any, len(props))
	for name, prop := range props {
		out[name] = adaptSchema(prop, a.notes)
	}
	a.result[schemaKeyProperties] = out
}

// adaptType adapts a type: null is nullable, a union of the others anyOf.
func (a *schemaAdapter) adaptType(value any) {
	list, isList := value.([]any)
	if !isList {
		if value == schemaTypeNull {
			a.nullable = true
		} else {
			a.result[keyType] = value
		}
		return
	}
	types, null := without(list, schemaTypeNull)
	a.nullable = a.nullable || null
	switch len(types) {
	case 0:
	case 1:
		a.result[keyType] = types[0]
	default:
		a.notes["converted a union 'type' to 'anyOf'"] = true
		a.unionAnyOf = unionAsAnyOf(types)
	}
}

// adaptAnyOf adapts the members of anyOf, or of oneOf, which Gemini does not
// take: it becomes anyOf, unless the object has both.
func (a *schemaAdapter) adaptAnyOf(key string, members []any) {
	if key == schemaKeyOneOf {
		if a.obj[schemaKeyAnyOf] != nil {
			a.notes["dropped unsupported key 'oneOf'"] = true
			return
		}
		a.notes["converted 'oneOf' to 'anyOf'"] = true
	}
	for _, member := range members {
		if m, ok := member.(map[string]any); ok && m[keyType] == schemaTypeNull {
			a.nullable = true
			continue
		}
		a.explicitAnyOf = append(a.explicitAnyOf, adaptSchema(member, a.notes))
	}
}

// adaptEnum adapts an enum: a null member is nullable, and an enum of anything
// but strings is dropped.
func (a *schemaAdapter) adaptEnum(list []any) {
	members, null := without(list, nil)
	a.nullable = a.nullable || null
	switch {
	case len(members) == 0:
	case allStrings(members):
		a.result[schemaKeyEnum] = members
	default:
		a.notes["dropped a non-string 'enum', losing its constraint"] = true
	}
}

// adaptConst adapts a const: a string is an enum of one (unless the object has
// an enum of its own), null is nullable, anything else is dropped.
func (a *schemaAdapter) adaptConst(value any) {
	switch c := value.(type) {
	case nil:
		a.nullable = true
	case string:
		if a.obj[schemaKeyEnum] != nil {
			return
		}
		a.notes["converted a string 'const' to an 'enum'"] = true
		a.result[schemaKeyEnum] = []any{c}
		if a.obj[keyType] == nil {
			a.result[keyType] = "string"
		}
	default:
		a.notes["dropped a non-string 'const', losing its constraint"] = true
	}
}

// done returns the adapted object: a single alternative left is merged into it
// (its own keys kept), several become its anyOf, and null its nullable.
func (a *schemaAdapter) done() map[string]any {
	result := a.result
	anyOf := a.explicitAnyOf
	if a.unionAnyOf != nil {
		anyOf = a.unionAnyOf
	}
	switch {
	case len(anyOf) == 1:
		if only, ok := anyOf[0].(map[string]any); ok {
			result = withDefaults(result, only)
		}
	case len(anyOf) > 1:
		result[schemaKeyAnyOf] = anyOf
	}
	if a.nullable {
		a.notes["converted 'null' to 'nullable'"] = true
		result["nullable"] = true
	}
	return result
}

// without returns list without its members equal to drop, and whether it held
// any.
func without(list []any, drop any) ([]any, bool) {
	out := make([]any, 0, len(list))
	for _, m := range list {
		if m != drop {
			out = append(out, m)
		}
	}
	return out, len(out) < len(list)
}

// unionAsAnyOf renders a union type as the equivalent anyOf.
func unionAsAnyOf(members []any) []any {
	anyOf := make([]any, 0, len(members))
	for _, member := range members {
		anyOf = append(anyOf, map[string]any{keyType: member})
	}
	return anyOf
}

// adaptEach adapts every item of a list of schemas.
func adaptEach(items []any, notes map[string]bool) []any {
	out := make([]any, 0, len(items))
	for _, item := range items {
		out = append(out, adaptSchema(item, notes))
	}
	return out
}

// allStrings reports whether every member of an enum is a string.
func allStrings(members []any) bool {
	for _, m := range members {
		if _, ok := m.(string); !ok {
			return false
		}
	}
	return true
}
