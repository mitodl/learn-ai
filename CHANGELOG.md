# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [2026.12.29.1] - 2026-12-29

### Changes

- **Tag Contact us tickets routed on a low-confidence pick** (#288) by zamanafzal@gmail.com
- **Route every Contact us ticket to the classifier's pick** (#283) by zamanafzal@gmail.com
- **Write the learner note as mitlearn-support** (#284) by zamanafzal@gmail.com

## [2026.12.23.2] - 2026-12-23

### Changes

- **Remove the unused drf-jwt authentication and its default secret** (#277) by tmacey@mit.edu
- **Add the learner's time zone to Contact us tickets** (#280) by zamanafzal@gmail.com
- **Warn when the learner note is on without the Learn cookie name** (#274) by zamanafzal@gmail.com

## [2026.12.22.1] - 2026-12-22

### Changes

- **Add programs, contracts and upgrade window to the learner note** (#276) by zamanafzal@gmail.com
- **Add the learner's MITx Online details to Contact us tickets as an internal note** (#264) by zamanafzal@gmail.com
- **Build rag_evaluation's GEval and answer relevance on ol-llm's builders** (#255) by tmacey@mit.edu
- **Update redis:7.4.12 Docker digest to 6b645a3** (#248) by 29139614+renovate[bot]@users.noreply.github.com
- **Update dependency @mitodl/smoot-design to v6.46.0** (#249) by 29139614+renovate[bot]@users.noreply.github.com

## [2026.12.17.1] - 2026-12-17

### Changes

- **Let the admin hide the Contact us escalate button** (#261) by zamanafzal@gmail.com
- **Update dependency astral-sh/uv to v0.13.13** (#251) by 29139614+renovate[bot]@users.noreply.github.com
- **Update mitodl/ol-python-base:3.14 Docker digest to 0d35057** (#247) by 29139614+renovate[bot]@users.noreply.github.com
- **Authenticate through mitol-apigateway and make global_id unique** (#238) by tmacey@mit.edu

## [2026.12.16.1] - 2026-12-16

### Changes

- **Generate support ticket subjects with the support bot's model, falling back to the learner's message** (#243) by zamanafzal@gmail.com
- **Honor default=False in is_enabled for feature flags** (#256) by mrbertrand@gmail.com
- **Trim the support review card to what the learner can act on** (#258) by zamanafzal@gmail.com
- **Show a readable browser and device on Zendesk tickets** (#242) by zamanafzal@gmail.com

## [2026.12.15.1] - 2026-12-15

### Changes

- **Refresh lockfiles and raise the redis pin for kombu 5.7** (#241) by mrbertrand@gmail.com
- **chore(deps): remove unused chromadb dev dependency** (#244) by 1447295+shaidar@users.noreply.github.com
- **Let the decision model pick the Zendesk Type, and rename support teams to groups** (#237) by zamanafzal@gmail.com
- **fix for related courses** (#229) by abeglova@mit.edu
- **Sign the anonymous thread cookie and require it on Canvas** (#225) by mrbertrand@gmail.com
- **Update dependency @typescript-eslint/utils to v8.75.0** (#183) by 29139614+renovate[bot]@users.noreply.github.com
- **Update dependency ai to v5.0.296** (#185) by 29139614+renovate[bot]@users.noreply.github.com
- **Update dependency astral-sh/uv to v0.13.12** (#186) by 29139614+renovate[bot]@users.noreply.github.com
- **Update dependency prek to v0.6.0** (#189) by 29139614+renovate[bot]@users.noreply.github.com
- **Pin dependencies** (#204) by 29139614+renovate[bot]@users.noreply.github.com
- **Update docker/dockerfile:1 Docker digest to 572cebb** (#211) by 29139614+renovate[bot]@users.noreply.github.com
- **Update dependency axios to v1.22.0** (#187) by 29139614+renovate[bot]@users.noreply.github.com
- **Read and write learner memory through ol-llm's memory interface** (#201) by tmacey@mit.edu

## [2026.12.9.1] - 2026-12-09

### Changes

- **Keep the /ai prefix in admin links on MIT Learn's API host** (#233) by zamanafzal@gmail.com
- **Count throttled chat requests with an OTel counter** (#230) by zamanafzal@gmail.com
- **Bump smoot-design to 6.44.1 for the tutor's multi-line math fix** (#231) by mrbertrand@gmail.com
- **Read signed thread cookies, and keep cookies on throttled responses** (#224) by mrbertrand@gmail.com
- **Send the ticket's reply-to back to the support widget after filing** (#210) by zamanafzal@gmail.com

## [2026.12.7.1] - 2026-12-07

### Changes

- **Route support tickets to a Zendesk group, type and priority with a decision model** (#218) by zamanafzal@gmail.com
- **Record learners' ratings as feedback scores on their Opik traces** (#228) by tmacey@mit.edu
- **Score rag_evaluation with Opik's metrics and an ol-llm judge** (#214) by tmacey@mit.edu
- **Make az login work under docker compose for the azure/ models** (#219) by tmacey@mit.edu
- **Name Azure models after their litellm_id, and allow an empty temperature in the admin** (#226) by mrbertrand@gmail.com
- **Read support replies the phrase lists miss with a decision model** (#209) by tmacey@mit.edu
- **Add Optibot configuration** (#221) by tmacey@mit.edu

## [2026.12.2.1] - 2026-12-02

### Changes

- `ab4dff4` Update learn-ai default models (#181) by mrbertrand@gmail.com

## [2026.12.1.1] - 2026-12-01

### Changes

- **Keep Canvas AskTIM conversations in one thread** (#213) by mrbertrand@gmail.com
- **Serve the Contact us widget's text from an admin-edited row** (#206) by zamanafzal@gmail.com

## [2026.11.24.1] - 2026-11-24

### Changes

- **Make the support bot sound less robotic and start a new request after filing** (#205) by zamanafzal@gmail.com

## [2026.11.23.1] - 2026-11-23

### Changes

- **Add a baseline comparison and failure reporting to rag_evaluation** (#176) by mrbertrand@gmail.com
- **Assert uv.lock stays on revision 5** (#178) by rhysyngsun@users.noreply.github.com
- **Run the chat models under the use case's ol-llm timeout and retries** (#199) by tmacey@mit.edu
- **Build local-dev from the dev group installed before any source** (#196) by christopher.chudzicki@gmail.com
- **chore: add a 7-day npm release-age gate to Yarn** (#198) by 1447295+shaidar@users.noreply.github.com

## [2026.11.19.1] - 2026-11-19

### Changes

- **Tell the support widget when the bot is waiting on Send or Cancel** (#191) by zamanafzal@gmail.com
- **File support intake tickets under a configured Zendesk brand and form** (#197) by zamanafzal@gmail.com
- **Throttle anonymous chat requests by client IP** (#184) by zamanafzal@gmail.com
- **Update dependency tornado to v6.6.1 [SECURITY]** (#193) by 29139614+renovate[bot]@users.noreply.github.com

## [2026.11.16.1] - 2026-11-16

### Changes

- **Update dependency soupsieve to v4 [SECURITY]** (#177) by 29139614+renovate[bot]@users.noreply.github.com
- **Update dependency opentelemetry-api to v1.45.2 [SECURITY]** (#179) by 29139614+renovate[bot]@users.noreply.github.com
- **Remove brotli uv exclude-newer override** (#175) by asad.ali@arbisoft.com
- **Answer support questions before taking a ticket** (#161) by zamanafzal@gmail.com

## [2026.11.13.1] - 2026-11-13

### Changes

- **Update dependency langchain-litellm to >=0.11,<0.12** (#124) by 29139614+renovate[bot]@users.noreply.github.com
- **Update all non-major dev-dependencies** (#162) by 29139614+renovate[bot]@users.noreply.github.com
- **Update dependency next to v15.5.29** (#163) by 29139614+renovate[bot]@users.noreply.github.com
- **Update redis Docker tag to v7.4.12** (#165) by 29139614+renovate[bot]@users.noreply.github.com
- **Update dependency starlette to v1.10.0** (#167) by 29139614+renovate[bot]@users.noreply.github.com
- **Update nginx Docker tag to v1.31.8** (#169) by 29139614+renovate[bot]@users.noreply.github.com
- **Update dependency oauthlib to v4.0.1 [SECURITY]** (#171) by 29139614+renovate[bot]@users.noreply.github.com
- **Trace chatbots through ol-llm and remove the custom Opik tracer** (#157) by tmacey@mit.edu
- **Update dependency ruff to v0.17.3** (#164) by 29139614+renovate[bot]@users.noreply.github.com

## [2026.11.10.1] - 2026-11-10

### Changes

- **Answer account questions about any of the learner's courses** (#152) by mrbertrand@gmail.com

## [2026.11.5.2] - 2026-11-05

### Changes

- **Cap litellm below 1.106** (#159) by mrbertrand@gmail.com
- **Update dependency prek to v0.5.7** (#122) by 29139614+renovate[bot]@users.noreply.github.com
- **Update dependency astral-sh/uv to v0.13.5** (#123) by 29139614+renovate[bot]@users.noreply.github.com
- **Update all non-major dev-dependencies** (#121) by 29139614+renovate[bot]@users.noreply.github.com
- **Lock file maintenance** (#131) by 29139614+renovate[bot]@users.noreply.github.com

## [2026.11.3.1] - 2026-11-03

### Changes

- **Update dependency mitol-drf-lint to v2026.8.28** (#126) by 29139614+renovate[bot]@users.noreply.github.com
- **Update dependency @typescript-eslint/utils to v8.72.1** (#149) by 29139614+renovate[bot]@users.noreply.github.com
- **Update dependency @mitodl/smoot-design to v6.39.1** (#148) by 29139614+renovate[bot]@users.noreply.github.com
- **Update dependency ai to v5.0.282** (#150) by 29139614+renovate[bot]@users.noreply.github.com
- **rag_evaluation command enhancements and bug fixes** (#137) by mrbertrand@gmail.com
- **Link restricted course pages and files only for enrolled learners** (#147) by mrbertrand@gmail.com
- **Route mit-learn API calls through one Learn client module** (#108) by mrbertrand@gmail.com
- **chore(deps): remove the unused social-auth packages** (#151) by 1447295+shaidar@users.noreply.github.com
- **Update dependency setuptools to v84 [SECURITY]** (#120) by 29139614+renovate[bot]@users.noreply.github.com
- **Record the requester's browser and device on intake tickets** (#140) by zamanafzal@gmail.com

## [2026.10.29.1] - 2026-10-29

### Changes

- **Answer learners' account questions in SyllabusBot** (#105) by mrbertrand@gmail.com
- **Say in the ticket body when nothing vouched for the requester** (#132) by zamanafzal@gmail.com
- **Remove temporary certifi exclude-newer exemption** (#138) by 34372316+arslanashraf7@users.noreply.github.com
- **fix(opik): document learn-ai's per-environment Opik client** (#136) by tmacey@mit.edu
- **remove search_url param** (#142) by ambady@mit.edu
- **Make production the default Docker build target and add a local-dev stage** (#141) by christopher.chudzicki@gmail.com
- **Add ol-llm and move opik to 2.2.94, keeping LLM cost on Opik spans** (#113) by tmacey@mit.edu
- **Update dependency starlette to v1.8.0** (#129) by 29139614+renovate[bot]@users.noreply.github.com
- **Update dependency ruff to v0.17.0** (#128) by 29139614+renovate[bot]@users.noreply.github.com
- **Update dependency uv_build to >=0.13.0,<0.14.0** (#130) by 29139614+renovate[bot]@users.noreply.github.com
- **Filter param support for recommendation bot** (#119) by ambady@mit.edu

## [2026.10.27.1] - 2026-10-27

### Changes

- **docs: point RELEASE.rst at CHANGELOG.md** (#135) by feoh@feoh.org
- **fix(deps): upgrade brotli to 1.2.1 for CVE-2026-111497** (#133) by asad.ali@arbisoft.com
- **Update dependency next to v15.5.28 [SECURITY]** (#116) by 29139614+renovate[bot]@users.noreply.github.com
- **Add certifi>=2026.10.19 constraint (eMudhra CA compromise)** (#118) by 34372316+arslanashraf7@users.noreply.github.com
- **Bump certifi to 2026.10.19 (eMudhra CA compromise)** (#117) by 34372316+arslanashraf7@users.noreply.github.com
- **Pass the LiteLLM proxy key so chat works behind the proxy** (#112) by mrbertrand@gmail.com

## [2026.10.22.1] - 2026-10-22

### Changes

- **Update all non-major dev-dependencies** (#52) by 29139614+renovate[bot]@users.noreply.github.com
- **Update docker/dockerfile:1 Docker digest to 4edf897** (#106) by 29139614+renovate[bot]@users.noreply.github.com
- **Lock file maintenance** (#58) by 29139614+renovate[bot]@users.noreply.github.com
- **Update dependency social-auth-core to v5 [SECURITY]** (#83) by 29139614+renovate[bot]@users.noreply.github.com
- **Don't continue a signed-in user's chat after logout** (#110) by mrbertrand@gmail.com
- **Add a support intake bot that files Zendesk tickets** (#98) by zamanafzal@gmail.com
