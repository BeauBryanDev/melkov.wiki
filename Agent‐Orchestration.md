# Agent Orchestration

This page covers the general tool-calling loop. This page
goes one level deeper into a specific, recurring pattern inside that loop:
how Melkov decides which museum to search first, when to give up on one
source and try another, and when to fall back to its own gallery - and,
just as importantly, which parts of that behavior are explicit policy versus
which parts are the orchestrator's own judgment at work.

## The museum-search cascade is a deliberate policy, not emergent behavior

The order Melkov tries external sources in - Met first, then Cleveland,
then Louvre or British Museum, then its own gallery as a last resort - is
written directly into the system prompt as an explicit instruction, not
something the model independently arrived at. The reasoning behind making
it explicit rather than leaving the choice to the model each time is
economic: without a stated default order, the natural alternative is Melkov
asking the user "should I search the Met or the Louvre?" before every art
lookup - an extra round trip, extra tokens, and friction for a decision the
user usually has no strong opinion about.

```
   1st: met_search        <- native REST API, most reliable
        |
        v (if empty or clearly off-target)
   2nd: cleveland_search   <- native REST API, comparable reliability to Met
        |
        v (if still empty or off-target)
   3rd: louvre_search /
        british_museum_search  <- Wikidata SPARQL proxy, weaker for
        |                          movement/style queries specifically
        v (after 2 failed museum calls across turns)
   4th: local_gallery_search   <- Melkov's own 22,258-image dataset,
                                   offered explicitly, not silently substituted
```

Met and Cleveland sit first because both expose real, actively maintained
REST search endpoints. Louvre and British Museum sit later because both are
served through a Wikidata proxy - functional, but weaker specifically for
style/movement-based queries, since neither source exposes a real
structured genre field for that kind of match for the same kind of structured-field gap
in Melkov's own training data).

## What is *not* hardcoded: judging whether results are actually relevant

Museum search results come back as structured data - title, artist, date,
image, source museum - but nothing in that structure tells the orchestrator
whether those results actually answer the user's question. A free-text
keyword match against a museum's API can return technically-matching but
practically-irrelevant results: searching for a specific painter can surface
a completely different artist whose record happens to share a keyword.

There is no similarity-scoring code checking this - no cosine similarity
threshold, no keyword-overlap heuristic. The orchestrator reads the returned
titles and artist names against what the user actually asked for and judges
fit the same way it judges anything else in the conversation: as language
understanding, not a scored pipeline step. When it judges the results a poor
match, it moves to the next source in the cascade rather than presenting
weak results as if they were sufficient - the same "nothing is invented"
principle that governs a tool's own error handling extends here to *evaluating* what a tool
returned, not just to what happens when a tool fails outright.

## The two-turn threshold before falling back to the gallery

The system prompt's stated policy is: after two museum-search calls come back
empty or off-target across the conversation, offer the local gallery instead
of continuing to try every remaining museum tool. This is again a deliberate
UX and token-economy choice, not a technical limitation - the remaining
museum tools would still work if called, but repeatedly retrying every
available source before saying anything to the user makes for a slow,
silent-feeling wait. Falling back to `local_gallery_search` after two misses
gives the user a concrete result quickly, drawn from real data (the same
curated dataset the VLM and CNN were trained on  rather than an empty-handed apology or
an indefinitely long search.

## Multiple tool calls in a single turn

The cascade above plays out across a conversation when a single source falls
short. Within a single turn, the orchestrator has also independently called
more than one museum tool when it judged that useful without being told to -
for example, querying both the Met and Cleveland in the same response when
asked to find artwork of the Roman emperor Claudius, likely because pieces
depicting a specific historical figure are realistically scattered across
collections rather than concentrated in one. That decision is not part of
the prescribed cascade (which is a sequential fallback policy, triggered by
failure); it is the same underlying tool-selection reasoning choosing to
broaden a search proactively rather than waiting for a first source to come
up short.