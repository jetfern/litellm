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

PROOF_PLACEHOLDER

## Type

New Feature

</details>
