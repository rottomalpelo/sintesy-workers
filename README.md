# sintesy-workers

Background jobs for [Sintesy](https://sintesy.co), run on GitHub Actions:

| Workflow | What it does | When |
|---|---|---|
| Image embeddings (`embed.yml`) | CLIP embeddings, tags and aesthetic score for archive images without one | every night, or by hand |
| Web embeddings (`embed-web.yml`) | the same for images saved from the web | every 6 hours |
| Works embeddings (`embed-works.yml`) | the same for works submitted by artists | every 3 hours |
| Web loops (`loops.yml`) | short loops for video saves | every 2 hours |
| Search vocabulary (`vocab.yml`) | text embeddings of the search vocabulary | every night |

The jobs only read public images and write results to the Sintesy database. The database key lives in the
repository secret `SUPABASE_SECRET_KEY` and is never in the code. No workflow runs on pull requests.
