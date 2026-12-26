# Contributing to Awesome AI Tools

Thanks for helping keep this list useful. It is curated: not every tool gets in, and that is what makes the list worth reading. Please read this page before opening a pull request — it takes three minutes and saves both of us a round trip.

⭐ If you use this list yourself, a star helps other people find it. It is entirely optional and has no effect on whether a submission is accepted.

## What belongs here

A submission should meet all of these:

1. **It exists and works today.** Publicly available and usable right now. No waitlists, "coming soon" pages, private betas or demo-only landing pages.
2. **It is about AI.** The product is an AI tool, model, framework, dataset, learning resource or piece of infrastructure for building with AI. General software with a small AI feature usually does not qualify.
3. **It adds something.** It does a job that the tools already listed in that section do not, or does it in a clearly different way (open source, runs locally, a different audience, a different approach).
4. **Someone other than its maker can vouch for it.** Independent evidence that people use it: a repository with real activity, coverage or discussion outside your own channels, app-store reviews, or a known organization behind it. New projects are welcome once they have this.

Things that are routinely declined:

- Thin wrappers around another company's model with nothing of their own, especially on domains built from someone else's product name (for example a third-party site named after a well-known video or image model).
- Yet another generic tool directory, prompt list or "100 free tools" page.
- Several submissions for the same product, or for a network of near-identical sites.
- Links with referral, affiliate or tracking parameters (`?ref=`, `?via=`, `utm_*`, …) and shortened URLs.
- Adult content generators, gambling or trading schemes, fake-engagement services, and tools whose main purpose is to evade plagiarism or AI-content detection.

Commercial products are welcome, and so are submissions by the people who built them — just say so in the pull request.

## How to add an entry

1. **Search first.** Use the repository search for the product name *and* its domain. Duplicates are closed.
2. **Pick the right section.** Each category has subsections; put the entry where a reader would look for it. If you are unsure, say so in the pull request and suggest one.
3. **Add one line, in alphabetical order** within the subsection:

   ```markdown
   - [Tool Name](https://example.com) - One sentence saying what it does and for whom.
   ```

4. **Write the description like a reference book, not an advert:**
   - one sentence, about 8–22 words, starting with a capital letter and ending with a period;
   - say what the tool *does* ("Transcribes meetings and produces searchable notes."), not how good it is;
   - no superlatives ("best", "revolutionary", "powerful", "seamless"), no prices, plan names, user counts or "free / no sign-up" claims, no emojis;
   - no model version numbers unless the version is part of the product's own name.
5. **Link to the official home page** over HTTPS — not a pricing page, a campaign page, an app-store redirect or a link with tracking parameters.
6. **Tags** are optional and only used when verifiable: add `` `open source` `` if the source is public under an open-source license, and `` `self-hosted` `` if it is designed to run on your own machine or server. There are no pricing tags.
7. **One product per pull request.** It keeps review fast and history readable.

## Opening the pull request

Fill in the pull-request template. In particular:

- state your relationship to the tool (creator, contributor, user, not affiliated);
- give one or two links to **independent** evidence that the tool is real and used (see point 4 above);
- tick the checklist honestly — incomplete templates are the most common reason for delay.

If an AI agent prepared the submission, that is fine, but a human must have checked it against this page. Pull requests that contain text addressed to automated reviewers, touch unrelated files, or rewrite large parts of the README are closed without review.

## Fixing or removing entries

Corrections are the most valuable contributions and are reviewed first:

- **Broken or moved link, rebrand, wrong description** — open a pull request that changes just that line and say what changed.
- **Discontinued product** — move it to [`AI_GRAVEYARD.md`](AI_GRAVEYARD.md) with a short note on what happened and when, instead of deleting it.
- **Not sure?** [Open an issue](https://github.com/eudk/awesome-ai-tools/issues) describing the problem.

## What happens next

- Pull requests are reviewed in batches, so a response can take a while. Please do not open a second pull request for the same tool.
- The maintainer may edit your description for neutrality and consistency before merging.
- Inclusion is an editorial decision. It is not an endorsement, and a declined submission is not a judgment on your product — the bar is simply "would a reader miss it if it were not here?".
- Entries are re-checked periodically. Tools that disappear, change purpose or turn out to be misleading are archived or removed.

## License

This list is published under [CC0 1.0](LICENSE). By contributing you agree that your contribution is released under the same terms.
