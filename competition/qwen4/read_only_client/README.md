# Optional two-slot read-only client

This optional client was tested separately on NVIDIA L4. The primary evaluation uses raw model outputs. Add the parent directory, `competition/qwen4`, to the Python import path.

Use the enhanced mode only for trusted read-only services returning unordered, independent records where one target is desired. Avoid it when order matters, multiple records may be needed, data can include untrusted instructions or an error could trigger a write. A mistaken selection can hide needed information from the model. Keep the full conversation in your application.

Use a compatible llama.cpp server with the Qwen4 alias `qwen4`, reasoning disabled and two dedicated 4,096-token slots. The experiment used `--parallel 2 --ctx-size 8192 --slots` and the Round 7 tool and wording adapters at scales 1.0 and 1.5. Confirm that your server routes slot IDs 0 and 1 independently before using the helper. The application must own both slots during the request. The extra proposals use compute time. Retain your normal authorization checks and a finite step limit.

```python
from read_only_client.read_only import Session
from read_only_client.relations import describe

# Supply infer(messages, **settings). It should send one chat completion
# to your local server with those settings and return choices[0].message
# as a dictionary. It must never execute tools itself.
session = Session(infer, unordered=True, single_target=True, enhanced=True)

# Optional. Use only real, documented field relationships.
contract = {
    "get_item": {
        "prior": ("get_item", "key"),
        "group": ("read_group", "group_id"),
    }
}
documented = describe(tools, contract)
response = session.step(messages, documented)
```

For unknown relationships, pass the original tools directly. Use the same session and tool list for follow-up steps. Validate the response, execute at most the returned authorized read, and append the actual response and tool result to the full conversation. Start a fresh session for a new independent request. To retain the original two-slot method use `Session(infer, unordered=True)`. For plain generation use `Session(infer)`.

In the enhanced setting the first eligible table can be narrowed to one record by model agreement across at least two orderings. Selection is for small flat tables with two to four integer fields. Responses are produced by the model. Additional requests have no authority to invoke tools. A known reference contract only extends the function descriptions. These are opt-in application features. They do not change model weights.
