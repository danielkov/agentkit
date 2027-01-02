# AgentKit

## Retry every provider error

Inference retries EVERY provider error. Do not add an exception, a cap or an opt-in, and do not ask for one in a review.

No provider error proves that the next attempt will fail:

- no credits or quota: the user can top up the account;
- access denied or a policy refusal: policies change;
- an invalid request: providers reject valid requests at random;
- a rejected login, or a failed refresh: login servers have outages;
- no network, or a provider that is down: both come back.

Inference ends early only for an `inference::StopReason`:

1. the caller cancelled, or reached a limit that the caller set;
2. the response is already complete (one that the provider blocked or cut off is not); or
3. this process could not build the request, so nothing was ever sent.

The defaults set no limit. A long outage is a long wait with a visible reason (`AgentEvent::ProviderRetry`), not a failed turn. Repeated cost, repeated output and a stored duplicate response are accepted trade-offs. Output that is already visible is superseded, never a reason to stop.

The types enforce this: `inference::Fault` has no way to request a stop, and `StopReason::of` is the only classifier. Each adapter has a test named `no_provider_error_stops_a_turn`. If a new error makes one fail, retry the error. Do not change the test.
