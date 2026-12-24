package gemini

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/gojargo/jargo/frames"
)

// declaredParameters converts one tool and returns its declared parameters,
// decoded for comparing as data.
func declaredParameters(t *testing.T, parameters string) any {
	t.Helper()
	decls := (&Adapter{}).FunctionDeclarations([]frames.Tool{{Name: "tool", Parameters: json.RawMessage(parameters)}})
	b, err := json.Marshal(decls[0]["parameters"])
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var got any
	if err := json.Unmarshal(b, &got); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	return got
}

func assertParameters(t *testing.T, parameters, want string) {
	t.Helper()
	got := declaredParameters(t, parameters)
	if w := wantJSON(t, want); !reflect.DeepEqual(got, w) {
		b, _ := json.Marshal(got)
		t.Fatalf("got  %s\nwant %s", b, want)
	}
}

// A schema as a generator writes it for a Go type with named nested types and
// pointer fields (an MCP server's tool, for one): the references are inlined,
// $defs leaves the schema, and every null becomes nullable. Gemini refuses the
// session setup on the $defs otherwise ("Unknown name \"$defs\"").
func TestToolSchemaReferencesAreInlined(t *testing.T) {
	adapterCapturedWarnings(t)
	assertParameters(t, `{
		"$schema":"https://json-schema.org/draft/2020-12/schema",
		"type":"object",
		"required":["serviceId","start","customer"],
		"properties":{
			"serviceId":{"type":"integer","description":"The service booked"},
			"staffId":{"type":["integer","null"],"description":"Who serves it; null: anyone"},
			"start":{"type":"string","format":"date-time"},
			"customer":{"$ref":"#/$defs/Customer","description":"Who the booking is for"},
			"vehicle":{"anyOf":[{"$ref":"#/$defs/Vehicle"},{"type":"null"}]},
			"channel":{"type":["string","null"],"enum":["phone","web",null]}
		},
		"additionalProperties":false,
		"$defs":{
			"Customer":{"type":"object","required":["name"],"properties":{
				"name":{"type":"string"},
				"phone":{"type":["string","null"],"examples":["+905551112233"]},
				"address":{"$ref":"#/$defs/Address"}
			},"additionalProperties":false},
			"Address":{"type":"object","properties":{"city":{"type":"string"}}},
			"Vehicle":{"type":"object","properties":{"plate":{"type":"string","deprecated":true}}}
		}
	}`, `{
		"type":"object",
		"required":["serviceId","start","customer"],
		"properties":{
			"serviceId":{"type":"integer","description":"The service booked"},
			"staffId":{"type":"integer","nullable":true,"description":"Who serves it; null: anyone"},
			"start":{"type":"string","format":"date-time"},
			"customer":{"type":"object","description":"Who the booking is for","required":["name"],"properties":{
				"name":{"type":"string"},
				"phone":{"type":"string","nullable":true,"example":"+905551112233"},
				"address":{"type":"object","properties":{"city":{"type":"string"}}}
			}},
			"vehicle":{"type":"object","nullable":true,"properties":{"plate":{"type":"string"}}},
			"channel":{"type":"string","nullable":true,"enum":["phone","web"]}
		}
	}`)
}

// The older definitions, a pointer with escapes and the whole schema resolve as
// well.
func TestToolSchemaReferencePointers(t *testing.T) {
	adapterCapturedWarnings(t)
	assertParameters(t, `{
		"type":"object",
		"properties":{
			"a":{"$ref":"#/definitions/A"},
			"b":{"$ref":"#/definitions/x~1y"},
			"c":{"$ref":"#/definitions/with%20space"},
			"d":{"$ref":"#/properties/a"}
		},
		"definitions":{"A":{"type":"string"},"x/y":{"type":"integer"},"with space":{"type":"boolean"}}
	}`, `{
		"type":"object",
		"properties":{
			"a":{"type":"string"},
			"b":{"type":"integer"},
			"c":{"type":"boolean"},
			"d":{"type":"string"}
		}
	}`)
}

// A recursive type cannot be written without references: inside itself it is
// cut to a plain object. A reference that does not resolve in the schema is
// dropped, the keys beside it kept.
func TestToolSchemaRecursiveAndUnresolvedReferences(t *testing.T) {
	logged := adapterCapturedWarnings(t)
	assertParameters(t, `{
		"type":"object",
		"properties":{
			"root":{"$ref":"#/$defs/Node"},
			"remote":{"$ref":"https://example.com/schema.json","description":"Elsewhere"}
		},
		"$defs":{"Node":{"type":"object","properties":{
			"name":{"type":"string"},
			"children":{"type":"array","items":{"$ref":"#/$defs/Node"}}
		}}}
	}`, `{
		"type":"object",
		"properties":{
			"root":{"type":"object","properties":{
				"name":{"type":"string"},
				"children":{"type":"array","items":{"type":"object"}}
			}},
			"remote":{"description":"Elsewhere"}
		}
	}`)
	warned := logged()
	for _, want := range []string{"recursive '$ref'", "does not resolve", "https://example.com/schema.json"} {
		if !strings.Contains(warned, want) {
			t.Errorf("the warning does not mention %q: %s", want, warned)
		}
	}
}

// Only the keys of Gemini's schema object are kept: the JSON Schema keywords it
// has no field for are dropped, the ones it can say otherwise are rewritten,
// and a parameter whose name is a keyword stays a parameter. Values (a default,
// an example) are kept as written, even when they look like a schema.
func TestToolSchemaKeepsOnlyGeminiKeys(t *testing.T) {
	logged := adapterCapturedWarnings(t)
	assertParameters(t, `{
		"type":"object",
		"$id":"urn:tool",
		"$comment":"generated",
		"properties":{
			"$ref":{"type":"string","description":"A parameter named $ref"},
			"kind":{"const":"booking"},
			"count":{"type":"integer","minimum":1,"exclusiveMaximum":10,"multipleOf":1,"readOnly":true},
			"value":{"oneOf":[{"type":"string"},{"type":"number"}],"title":"Value"},
			"tags":{"type":"array","items":{"type":"string"},"uniqueItems":true,"minItems":1},
			"filter":{"type":"object","default":{"$ref":"kept","x-a":1},"example":{"type":"null"}},
			"both":{"allOf":[{"type":"string"}],"not":{"type":"number"}},
			"none":{"type":"null"}
		},
		"patternProperties":{"^x":{"type":"string"}},
		"dependentRequired":{"a":["b"]}
	}`, `{
		"type":"object",
		"properties":{
			"$ref":{"type":"string","description":"A parameter named $ref"},
			"kind":{"type":"string","enum":["booking"]},
			"count":{"type":"integer","minimum":1},
			"value":{"anyOf":[{"type":"string"},{"type":"number"}],"title":"Value"},
			"tags":{"type":"array","items":{"type":"string"},"minItems":1},
			"filter":{"type":"object","default":{"$ref":"kept","x-a":1},"example":{"type":"null"}},
			"both":{},
			"none":{"nullable":true}
		}
	}`)
	warned := logged()
	for _, want := range []string{
		"'$id'", "'exclusiveMaximum'", "'allOf'", "'patternProperties'", "'oneOf' to 'anyOf'",
		"'const' to an 'enum'", "'nullable'",
	} {
		if !strings.Contains(warned, want) {
			t.Errorf("the warning does not mention %s: %s", want, warned)
		}
	}
}

// A union of several types and null stays an anyOf, with nullable beside it;
// an anyOf left with one member besides null is that member, the keys written
// beside the anyOf kept over the member's.
func TestToolSchemaNullableUnions(t *testing.T) {
	adapterCapturedWarnings(t)
	assertParameters(t, `{
		"type":"object",
		"properties":{
			"value":{"type":["string","number","null"]},
			"note":{"anyOf":[{"type":"string","description":"inner"},{"type":"null"}],"description":"outer"},
			"only":{"anyOf":[{"type":"null"}]}
		}
	}`, `{
		"type":"object",
		"properties":{
			"value":{"anyOf":[{"type":"string"},{"type":"number"}],"nullable":true},
			"note":{"type":"string","description":"outer","nullable":true},
			"only":{"nullable":true}
		}
	}`)
}
