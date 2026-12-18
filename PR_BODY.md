## Description

This adds JetFern as a JSON-configured OpenAI-compatible provider. JetFern users can route chat requests through its default or configured API base, and the DeepSeek V4.1 Flash model has its pricing and capability metadata available for routing and spend calculation.

<details>
<summary>Details</summary>

## TLDR

Problem this solves:

- JetFern is not available as a configured OpenAI-compatible provider.
- Its model pricing and capability metadata are absent from LiteLLM.

How it solves it:

- Registers JetFern base URL and environment variables in the JSON provider catalog.
- Adds the model row to both cost-map copies with capability flags.
- Adds focused provider resolution and cost regression tests.

## User Flow

Before: a JetFern user cannot select the provider through LiteLLM's provider name.

1. They send a request using `jetfern/deepseek-v4.1-flash-1017`.
2. LiteLLM cannot resolve JetFern's provider configuration and base URL.
3. The request does not reach JetFern through the configured provider route.

After: the same request resolves JetFern and its model metadata.

1. They set `JETFERN_API_KEY`, optionally set `JETFERN_API_BASE`, and send the same model name.
2. LiteLLM resolves provider `jetfern` and uses the configured base URL.
3. Pricing and capability metadata are available for the request and spend calculation.

## Pre-Submission checklist

- [ ] For LLM translation changes, I recorded the live before/after proof for each affected endpoint, SDK-only path, and provider route prior to marking this PR ready or asking for review
- [x] I have added meaningful tests
- [ ] My PR passes all required CI/CD checks
- [x] My PR's scope is isolated to the provider registration and model metadata
- [ ] Every automated review on my PR's latest commit has finished

## Screenshots / Proof of Fix

The unpatched 1.114.1 wheel rejects the provider. With this branch's provider entry, the same live calls succeed. The cost row is registered with `litellm.register_model()` because the 1.114.1 wheel compiles its bundled cost map.

<details>
<summary>Live proof script</summary>

```python
import os, json, litellm
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
import sys; M = sys.argv[1]
def run():
    try:
        r = litellm.completion(model=M, messages=[{"role":"user","content":"Reply with exactly: pong"}], max_tokens=200)
        print("non-stream OK:", repr(r.choices[0].message.content), "usage:", r.usage.prompt_tokens, r.usage.completion_tokens, "cost $%.8f" % litellm.completion_cost(r))
        s = litellm.completion(model=M, messages=[{"role":"user","content":"Count 1 to 5."}], max_tokens=200, stream=True)
        txt = "".join((c.choices[0].delta.content or "") for c in s)
        print("stream OK:", repr(txt[:60]))
        tools=[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
        t = litellm.completion(model=M, messages=[{"role":"user","content":"What's the weather in Paris? Use the tool."}], tools=tools, max_tokens=300)
        tc = t.choices[0].message.tool_calls
        print("tool call OK:", tc[0].function.name, tc[0].function.arguments if tc else None)
    except Exception as e:
        print("ERROR:", type(e).__name__, str(e)[:300])
run()
```

</details>

```text
$ pip install litellm==1.114.1   # PyPI, unpatched
$ python proof.py jetfern/deepseek-v4.1-flash-1017
ERROR: BadRequestError litellm.BadRequestError: LLM Provider NOT provided. Pass in the LLM provider you are trying to call. You passed model=jetfern/deepseek-v4.1-flash-1017
 Pass model as E.g. For 'Huggingface' inference endpoints pass in `completion(model='huggingface/starcoder',..)` Learn more: https://docs.litellm.ai/

# after: same install + this PR's providers.json "jetfern" entry; the cost row is registered with litellm.register_model() because the 1.114.1 wheel compiles its bundled cost map
$ python proof.py jetfern/deepseek-v4.1-flash-1017
registered cost rows: ['jetfern/deepseek-v4.1-flash-1017']
non-stream OK: 'pong' usage: 10 3 cost $0.00000395
stream OK: '1, 2, 3, 4, 5.'
tool call OK: get_weather {"city":"Paris"}
```

## Type

New Feature

</details>
