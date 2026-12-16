# learn-ai

![CI Workflow](https://github.com/mitodl/learn-ai/actions/workflows/ci.yml/badge.svg)

This application provides backend API endpoints to access various AI chatbots.

**SECTIONS**

1. [Initial Setup](#initial-setup)
2. [Configuration](#configuration)
3. [Committing & Formatting](#committing--formatting)
4. [Sample Requests](#sample-requests)
5. [Langsmith Integration](#langsmith-integration)
6. [Posthog Integration](#posthog-integration)
7. [Opik Integration](#opik-integration)
8. [Architecture Overview](#architecture-overview)
9. [RAG Evaluation](#rag-evaluation)

## Initial Setup

Learn-AI follows the same [initial setup steps outlined in the common OL web app guide](https://mitodl.github.io/handbook/how-to/common-web-app-guide.html).
Run through those steps **including the addition of `/etc/hosts` aliases**, but skip `createsuperuser`: learn-ai only
authenticates users through the API gateway, so a password account can't log in. Log in once through the gateway as
a Keycloak user (e.g. `admin@odl.local` from the local realm), then run
`docker compose run --rm web python manage.py promote_user admin@odl.local --promote --superuser`.

- The backend app runs locally on port 8005.
- A simple frontend sandbox runs at port 8003.

You can start it by running `docker compose up`

## Configuration

Configuration can be put in the following file which is gitignored:

```
mit-learn/
  ├── env/
      ├── backend.local.env
      └── frontend.local.env
```

You will need at minimum the following environment variable to run locally:

```
# In backend.local.env
OPENAI_API_KEY=<your_openai_api_key>
```

For chatbots that depend on MIT Learn contentfiles, including VideoGPT and AssessmentGPT, you will also need a Learn API token:

```
# In backend.local.env
LEARN_ACCESS_TOKEN=<your_learn_access_token>
```

You can obtain the value for this from the kubernetes RC learn-ai-app pod for learn-ai.

### Azure OpenAI models

The `azure/` models (e.g. `azure/gpt-4o`, `azure/gpt-5.2`) authenticate with an Entra token, not an API key, because the Azure OpenAI accounts have key auth turned off. Locally the token comes from an `az login` session inside the containers. That needs an MIT account in the `ol-eng-developer` Entra group, which can call the CI Azure OpenAI accounts and nothing else (ask the owners of the `owner-ol-eng-developer` list to be added). Without it, keep using `OPENAI_API_KEY`. Leave `AI_PROXY_CLASS` unset: with a proxy configured, `azure/` models go to the proxy and the login is never used.

1. Build the images with the Azure CLI. It is left out by default because it adds about 700 MB. Export the variable from your shell profile so later rebuilds keep it:

   ```
   export LEARN_AI_INSTALL_AZURE_CLI=true
   docker compose build web celery
   ```

2. Add to `backend.local.env`:

   ```
   AZURE_OPENAI_ENDPOINT=https://ol-openai-learn-ai-ci.openai.azure.com/
   AZURE_OPENAI_API_VERSION=v1
   AZURE_TOKEN_CREDENTIALS=AzureCliCredential
   ```

   `AZURE_TOKEN_CREDENTIALS` sends `DefaultAzureCredential` straight to the CLI login instead of probing for a managed identity first.

3. Start the stack and log in once. The login lives in the `azure_cli` volume, which `web` and `celery` share, so it survives container restarts. To log out of both, run `docker compose exec web az logout`, then `docker compose restart web celery`, because each running process keeps the token it already has until that token nears expiry (`docker compose down -v` also deletes the database volume):

   ```
   docker compose up -d
   docker compose exec web az login --allow-no-subscriptions --use-device-code
   ```

4. The `azure/` models are added disabled. Enable the ones you want under LLM models in the Django admin, then pick one in the sandbox or set it as a default (e.g. `AI_DEFAULT_MODEL=azure/gpt-4o`).

To check the login and the role assignment without going through a chatbot:

```
docker compose exec web python manage.py shell -c "import litellm; from ai_chatbots.utils import get_azure_openai_kwargs; kw = get_azure_openai_kwargs(); print(litellm.completion(model='azure/gpt-4o', api_base=kw['api_base'], messages=[{'role': 'user', 'content': 'Reply with OK'}], **kw['model_kwargs']).choices[0].message.content)"
```

A 401 `AuthenticationError` saying your account "lacks the required data action" means the login worked but your account is not in the group yet. If you were added recently, run `az login` again, then `docker compose restart web celery` so the running processes drop their cached token.

### Frontend Configuration & EdX integration

The local Docker environment points MIT Learn and OpenEdx integrations to RC by default so course, block, contentfile, and transcript data all come from the same environment. If you need to point local development at production instead, override the related MIT Learn and OpenEdx URLs together in your local env files.

Some parts of the frontend sandbox (VideoGPT and AssessmentGPT) query OpenEdx APIs. In lieu of a locally running OpenEdx instance in sync with a Learn instance, you can proxy OpenEdx requests to an RC instance. For this to work, you must add `OPENEDX_SESSION_COOKIE_VALUE` to your `frontend.local.env` file.

In order to get the actual value for this, go to https://courses.rc.learn.mit.edu/auth/login/ol-oauth2/?auth_entry=login and complete login. Then check your cookies for the site via your browser's developer tools. Look for `mitxonline-qa-edx-lms-sessionid` and use that cookie's value for `OPENEDX_SESSION_COOKIE_VALUE`

Some caveats:

- The VideoGPT and AssessmentGPT tabs default to a video/problem from the [Structure of Materials (MITxT+3.012Sx)](https://rc.learn.mit.edu/?resource=5124) course. The OpenEdx blocks API only returns content for courses you are enrolled in, so either [enroll in that course on RC Learn](https://rc.learn.mit.edu/courses/course-v1:MITxT+3.012Sx) or use the "Edit" button to select a unit from a course you are already enrolled in on https://courses.rc.learn.mit.edu.
- VideoGPT can only answer questions about videos whose course content has been ingested into the RC Learn API (check `https://api.rc.learn.mit.edu/api/v1/contentfiles/?edx_module_id=<video block id>`). Selecting a video from a course that has not been ingested will result in a "No contentfile found" error.
- OpenEdx rotates the session id whenever you log in, so logging in to the RC OpenEdx site again (even in another tab) invalidates the cookie value you previously copied. If OpenEdx API requests start failing with auth errors such as "Anonymous users cannot access another user's blocks", grab a fresh cookie value and recreate the frontend container with `docker compose up -d --force-recreate watch`.

## Committing & Formatting

Code checks run with [prek](https://prek.j178.dev/), which reads `.pre-commit-config.yaml`. The `prek` check runs all hooks on pull requests, and [autofix.ci](https://autofix.ci/) pushes a commit with any fixes they make.

Install the locked Python and frontend dependencies, then replace any existing pre-commit git hook:

```bash
uv sync
(cd frontend-demo && corepack enable && yarn install --immutable)
uv run prek install -f
```

Running prek checks the repository's formatting and lint rules:

```bash
uv run prek run --all-files
```

To automatically install prek hooks when cloning a repo, you can run this:

```bash
git config --global init.templateDir ~/.git-template
uv run prek init-templatedir ~/.git-template
```

## Sample Requests

Run the following curl command to test the HTTP recommendation agent API:

```
curl 'http://ai.open.odl.local:8002/http/recommendation_agent/' \
  -H 'Accept: */*' \
  -H 'Connection: keep-alive' \
  -H 'Origin: http://ai.open.odl.local:8002' \
  -H 'Referer: http://ai.open.odl.local:8002/' \
  -H 'User-Agent: Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36' \
  -H 'accept-language: en-US,en;q=0.9' \
  -H 'content-type: application/json' \
  --data-raw '{"message":"I am curious about AI applications for business"}' \
  --verbose
```

## Langsmith Integration

[Langsmith](https://smith.langchain.com) can be used to manage the AI agent prompts and monitor their usage, costs, and outputs.
To enable this functionality, you need to perform the following steps:

1. Create a free Langsmith account and obtain an API key.
2. Add the following to your backend environment variables:
   ```
   LANGSMITH_TRACING=true
   LANGSMITH_API_KEY=<your_api_key>
   LANGSMITH_ENDPOINT=https://api.smith.langchain.com
   LANGSMITH_PROJECT=<any_project_name_you_want>
   ```

On the langsmith UI, there is a "Prompts" menu button on the left side that will load a list of
them. Each environment will have its own set of prompts (each prompt will have a "\_dev/rc/prod"
suffix). If you click on one for details, there will be an "Edit in Playground" button at top
right that will let you make/test changes. The prompts are cached in redis so if changes are
made and you want them to take effect right away, you can run a new `clear_prompt_cache` management
command.

If you need to update a prompt, you have 2 options:

- Update it directly from the LangSmith prompt UI
- Use the "update_prompt" management command (ex: `./manage.py update_prompt --prompt syllabus`). If the
  prompt already exists in LangSmith and has a different value, you will need to manually confirm
  the change. This may happen if someone had editied the prompt in the Langsmith UI, in which
  case you should consult with the editor, merge the changes together into the hardcoded `prompts.py`
  value, and then run the management command again.

## PostHog Integration

[PostHog](https://us.posthog.com) can be used instead of or in addition to Langsmith for monitoring agent usage, costs, and outputs.
To enable this functionality, you need to perform the following steps:

1. Create a free PostHog account and obtain an API key.
2. From the left sidebar, click "Settings", then "Account->Feature previews", and enable "LLM Analytics"
3. Add the following to your backend environment variables:
   ```
    POSTHOG_PERSONAL_API_KEY=phx_......
    POSTHOG_PROJECT_API_KEY=phc_......
    POSTHOG_PROJECT_ID=project_id
    POSTHOG_API_HOST=https://app.posthog.com
   ```
4. You now should be able to see AI traces and generations by clicking "Analytics->LLM analytics" in the left sidebar.

## Opik Integration

[Opik](https://github.com/comet-ml/opik) can be used for tracing agent runs against MIT OL's self-hosted
Production Opik, which sits behind a Keycloak-fronted APISIX gateway. Every environment traces to that one
instance and project. Tracing goes through [ol-llm](https://github.com/mitodl/ol-llm)'s `traced_chat`, which
records `OL_LLM_ENVIRONMENT` as each trace's environment (falling back to `MITOL_ENVIRONMENT`), which is how
the environments are told apart; the deployed stacks set it. SDK requests authenticate with a Keycloak JWT
obtained via the client-credentials grant; ol-llm fetches, caches, and refreshes the token (see the
[OPIK_SDK_KEYCLOAK_AUTH doc](https://github.com/mitodl/ol-infrastructure/blob/main/src/ol_infrastructure/applications/opik/OPIK_SDK_KEYCLOAK_AUTH.md)
for the gateway architecture).

To enable it, add the following to your backend environment variables:

```
OPIK_URL_OVERRIDE=https://opik.ol.mit.edu/api/
OPIK_WORKSPACE=default
OL_LLM_ENVIRONMENT=dev
OPIK_KEYCLOAK_TOKEN_URL=https://sso.ol.mit.edu/realms/ol-platform-engineering/protocol/openid-connect/token
OPIK_KEYCLOAK_CLIENT_ID=opik-learn-ai-qa
OPIK_KEYCLOAK_CLIENT_SECRET=<from Vault>
```

learn-ai has a client of its own in each environment, `opik-learn-ai-<env>`, in the Production Keycloak
realm. Its id and secret come from Vault at `secret-opik/sdk-learn-ai` in that environment's Vault (written
by the Production keycloak substructure); in Kubernetes they are synced via the Vault Secrets Operator, and
for local development you can use the QA client's, from the RC learn-ai-app pod.
Do **not** set `OPIK_API_KEY`: ol-llm refuses to start with it alongside the `OPIK_KEYCLOAK_*` variables.
When `OPIK_URL_OVERRIDE` is set, each chatbot turn is one Opik trace in the `learn-ai` project, named and
tagged by its bot's use case and grouped by conversation thread, alongside any Langsmith/PostHog
integrations.

## Architecture Overview

### Client-Server communication

Interaction between users and AI agents is handled via [Django Channels](https://channels.readthedocs.io/en/latest/) (which allows for asynchronous communication), in particular the [AsyncHttpConsumer](https://channels.readthedocs.io/en/latest/topics/consumers.html#asynchttpconsumer) class. `AsyncHttpConsumer` can handle streaming responses asynchronously so as not to block other requests.

These consumer classes can be considered roughly equivalent to Django views. The corresponding url assignment for each consumer is defined in the `routing.py` file instead of `urls.py`

The bulk of the relevant code for this is in the `ai_chatbots.consumers` module. Each chatbot agent has a corresponding consumer class that inherits from the BaseBotHttpConsumer class which provides common functionality. The most important functions are as follows:

- `create_chatbot`: not implemented in the base class; instantiates a chatbot agent of the appropriate type.
- `process_message`: serialize the JSON request data from the client
- `assign_thread_cookies`: determine via cookies which "thread" (ie chat session) that the user request is a part of (may be a new or existing session).
- `prepare_response`: determine which user and chat session this request is intended for, and set up a django channel layer for the response
- `start_response`: assign required headers for a streaming chunked response.
- `create_checkpointer`: Create an instance of a "checkpointer" - a langgraph term for an object that manages and stores all messages (human and AI) that make up a chat session. Currently this is always a custom `AsyncDjangoCheckpointer` class which uses the Django ORM to save chat session messages.
- `handle`: the main function of any `AsyncHttpConsumer` class. It executes the functions mentioned above, sends the user message to the chatbot agent, streams back its response, handles errors if necessary, then closes the channel connection.

Currently there are four consumer classes for each of the four different chatbot agents:

- `RecomnmendationBotHttpConsumer` -> `ResourceRecommendationBot`
- `SyllabusBotHttpConsumer` -> `SyllabusBot`
- `VideoGPTBotHttpConsumer` -> `VideoGPTBot`
- `TutorBotHttpConsumer` -> `TutorBot`

### Chatbot Agents

The education-focused AI chatbots mentioned above located in the `ai_chatbots.chatbots` module. They are built on the [LangGraph framework](https://langchain-ai.github.io/langgraph/concepts/why-langgraph/), which enables the construction of simple to advanced agentic logic workflows.

Langgraph workflows, or ["graphs"](https://langchain-ai.github.io/langgraph/concepts/low_level/), are defined by ["nodes"](https://langchain-ai.github.io/langgraph/concepts/low_level/#nodes) - typically large language models (LLM's) such as OpenAI's GPT or Anthropic's Claude - connected by ["edges"](https://langchain-ai.github.io/langgraph/concepts/low_level/#edges) that determine how data - ["state"](https://langchain-ai.github.io/langgraph/concepts/low_level/#state) - is passed between the user and the node(s) that make up the graph. Some nodes can be "tools" (i.e. functions) that perform tasks like retrieving data from an external search API and then return results back to another node.

Each of the chatbot classes in the `ai_chatbots.chatbots` module is actually a functional wrapper around an agent workflow/graph that manages various traits affecting the behavior of the graph: the LLM model to use, system prompt, new or existing "thread" (chat session), available tools, etc.

The base class from which all the chatbots inherit is `BaseChatbot` which provides some core functions, that are customized for each chatbot type:

- `get_llm`: instantiates an LLM via the `ChatLiteLLM` class which allows for interopability between numerous
  LLM providers.
- `create_tools`: specifies the list of tools (functions) if any that the graph node(s) will have access to. These tools are generally defined in the `ai_chatbots.tools` module.
- `create_agent_graph`: defines the agent graph. This will be explained in detail further below.
- `get_completion`: invokes the graph and yields its response chunk by chunk.

The current chatbot classes that inherit from this base class are:

- `ResourceRecommendationBot` - find MIT learning resources that match a user's interests based on their feedback and background. This bot makes use of a tool to query the MIT Learn resource vector search API.
- `SyllabusBot` - answer user questions about specific courses, programs or other learning resources. This
  bot uses a tool that queries the MIT Learn contentfile vector search API, filtering by the readable_id of
  the resource.
- `VideoGPTBot` - answers questions about a specific EdX course video. The chatbot calls a tool which searches the MIT Learn contentfile vector search API, using a filter based on a provided edx module id and video transcript block id.
- `TutorBot` - Provides assistance to users working though EdX course problem sets. The graph, tools, and prompts for this chatbot are primarily defined in an external repository - [open-learning-ai-tutor](https://github.com/mitodl/open-learning-ai-tutor/)

When accessing the SyllabusBot and TutorBot via Canvas endpoints, a `canvas_token` auth header needs to be passed for each request.
The value of this token locally is based on the environment variable `CANVAS_AI_TOKEN`.
To retrieve the value from RC or prod if needed for testing, you can run this command:
`kubectl describe apisixconsumer canvas-agent -n learn-ai`

#### Agent graphs

The `BaseChatbot` class explicitly defines a sample graph made up of an LLM node, tool node, and the edges connecting them. It is intended only as a reference to provide some guidance on how to construct your own.

Most of the implemented chatbots (Recommendation, Syllabus, VideoGPT)
make use of langrgaph's [create_react_agent](https://langchain-ai.github.io/langgraph/reference/agents/#langgraph.prebuilt.chat_agent_executor.create_react_agent) helper function which creates an agent graph that calls tools in a loop as needed, and provides the option for a "pre_model_hook" that can call functions or nodes before each call to the main LLM node.

For these bots, that hook is a summarization node (defined in `ai_chatbots.api`). When the number of tokens making up a message exceeds a certain threshold, a summary of the conversation is generated, replacing most of the previous individual messages. This helps reduce both the cost and response time of LLM calls. This graph can be visualized in a django shell as follows:

```python
from ai_chatbots.chatbots import *
from IPython.display import Image

rec_bot = ResourceRecommendationBot("recommender") # or any other bot
rec_graph = rec_bot.create_agent_graph()
Image(rec_graph.get_graph().draw_mermaid_png())
```

![Summarization Agent Graph](images/summarization_agent_graph.png)

The Tutorbot's graph is defined in the [open-learning-ai-tutor](https://github.com/mitodl/open-learning-ai-tutor/) repository:

```python
from open_learning_ai_tutor.tutor import Tutor
from unittest.mock import MagicMock
from IPython.display import Image

tutor_graph = Tutor(MagicMock())
Image(tutor_graph.app.get_graph().draw_mermaid_png())
```

![Tutor Agent Graph](images/tutor_agent.output.png)

#### Agent tools

The tools that you define for use by an agent graph should include the following:

- Descriptive docstrings for the function that help an LLM understand how it should be used.
- A schema class (based on the pydantic `BaseModel` class) with descriptive docstrings that tells the LLM what the required/optional parameters for the tool are and what their valid values can be.

#### Agent system prompts

The default prompts used for each chatbot are specified either in Langsmith if enabled (see the [langsmith integration](#langsmith-integration) section above), otherwise the values in the `ai_chatbots/prompts` module are used. They are retrieved (and can be overridden) during the `__init__` call of each chatbot class.

## RAG Evaluation

A management command (`rag_evaluation`) has been provided to calculate various evaluation metrics on the chatbots. It answers each bot's cases with each model and prompt, then scores the answers as Opik experiments: the cases are seeded as an Opik dataset in the `learn-ai` project, named for the bot, its data files and a hash of the cases, and each model and prompt is one experiment on it. The metrics are Opik's judge metrics, and the judge calls its model through ol-llm under the `eval-judge` use case, so its calls are traced and costed like any other learn-ai call. `OL_LLM_EVAL_JUDGE_TIMEOUT_SECONDS` and `OL_LLM_EVAL_JUDGE_MAX_RETRIES` override its timeout and retries.

The command needs `OPIK_URL_OVERRIDE` (see [Opik Integration](#opik-integration)) to record experiments. Without an Opik, set `OL_LLM_EXPERIMENT_BACKEND=memory` to score in the process and record nothing. The default judge runs on Bedrock, so it needs AWS credentials that can invoke it (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_DEFAULT_REGION`, or a profile).

The command takes the following optional parameters:

- `models`: Comma-delimited list of models that the chatbots will use to answer questions. If none are provided, it will use all the enabled `ai_chatbots.models.LLMModel` objects in the database, sorted by id, so make sure have all the necessary API keys in your environment.
- `eval_model`: The LLM model that will act as a "judge" and calculate the metrics, in the ol-llm model catalog's `provider:model` form. The default is `bedrock:us.anthropic.claude-sonnet-5`. The catalog must list it, and the command refuses a judge that is also one of the `models` under test. Without AWS access, use `openai-chat:gpt-5.4` (OpenAI's Chat Completions API), which works as a judge with the packages learn-ai installs. An `openai:` judge (OpenAI's Responses API) currently fails on every judge call: it needs ol-llm's `openai` extra, whose openai 3 the litellm that learn-ai pins does not accept.
- `bots`: Comma-delimited list of bots to evaluate. If not provided, all chatbots will be evaluated. `syllabus_canvas` is the Canvas syllabus bot, judged on the same `syllabus` cases with its own prompt.
- `data-file`: Input data file containing questions and expected answers, or several separated by commas. See test_json/rag_evaluation.json for the required format.
- `prompts`: If true, include alternative prompts to test against in addition to the default prompt per chatbot.
- `prompts-file`: The file containing alternative prompts to test. See `test_json/rag_evaluation_prompts.json` for the required format.
- `output-file`: The file to write results to. If not specified, results will only be sent to stdout.
- `max-concurrent`: The max number of test cases to answer, and to score, concurrently. Default is 1.
- `require-expected`: Score context precision and recall against the expected answers, plus hallucination, answer relevance and context relevance. Cases without an expected answer are skipped, with a count.
- `correctness-only`: Judge answers against their expected answers. Cases without one are skipped, with a count. Correctness passes an answer that answers the question with fewer of the examples or reasons the expected answer lists. The syllabus and video bots are also scored on hallucination, which fails any claim their retrieved material doesn't back up.
- `pairwise`: Also ask the judge, for each question, whether each model answered better than the first model in `models` (the reference), with the same prompt. The judge sees the question and both answers with what each retrieved, not the expected answer, and is asked in both orders; when the two orders disagree it is a tie. Each model's wins, losses and ties against the reference are reported separately.
- `pairwise-only`: Judge only pairwise, with no other metric. For cases without expected answers.
- `sample`: Judge a seeded random sample of this many cases per bot. Default: every case.
- `seed`: The sample's seed. The default is fixed, so two runs judge the same cases.
- `baseline`: Compare the other model in `models` (which may name just that one) with this one and give a verdict (see below). Judged pairwise, plus Correctness (and hallucination, for the syllabus and video bots) with `correctness-only`; `--bots tutor` alone is judged on TutoringQuality, against the problem, its solution and the conversation so far.
- `gate`: Run each bot's evaluation gate instead (see below). Takes `bots` to pick the gates, and `max-concurrent`, `output-file` and `error-log-file`. Each gate logs its errors to its own file, named with the bot after the `error-log-file` stem (e.g. `rag_evaluation_errors_syllabus.log`).
- `baseline-prompt`, `candidate-prompt`: A text file with that side's prompt (default: the bot's own); the file name, without its extension, labels it. Need `baseline` and a single bot. Both sides can use the same model if their prompts' labels differ.

Make sure that you have the `LEARN_ACCESS_TOKEN` env variable set, otherwise most bots will not return valid contentfile search results.

Every run reports what it could not measure instead of dropping it: answers that failed or came back empty, search tools that returned their error result, account tools called for a case without made-up learner records (the live account APIs are never called), judge errors, and pairwise judgements skipped for a missing answer. The report lists each one and says `INCOMPLETE RUN` at the top and bottom. A judge error is never shown as a score: it is left out of means and pass counts ("passed/judged"), and a metric with nothing judged shows "not judged".

### Metrics and thresholds

Without a metric flag, answers are scored on Opik's Hallucination and AnswerRelevance and on two GEval rubrics, Helpfulness and ContextRelevance. deepeval's Faithfulness maps to Hallucination (lower is better), which fails a claim the retrieved material doesn't back as well as one it contradicts. deepeval's ContextualRelevancy has no Opik counterpart that needs no expected answer, so ContextRelevance judges the retrieved material against the question. Each experiment ends with a report of every metric's mean against its threshold (`ai_chatbots/evaluation/metrics.py`). The thresholds are advisory and are a first guess: Opik's scores aren't comparable with deepeval's, so set them again from the first full runs.

### Evaluation gates

`ai_chatbots/evaluation/gates.py` declares each bot's gate: its data files, metrics, judge and thresholds. `--gate` runs them on each bot's default model and prompt. Every gate is advisory: it reports and does not fail the command. The data files are the golden sets, so changing one is a reviewed change, and the Opik dataset a run seeds is named with a hash of its cases.

### Comparing a candidate with the baseline

`--baseline` compares two sides, each a model and a prompt, case by case. For each measure (pairwise preference, Correctness or TutoringQuality when judged, and each code check: follow-up offers for recommendation, syllabus and video, unlinked resources and bare URLs for recommendation) every case comes out candidate better, worse or the same. A measure is flagged "clearly worse" when the candidate is worse more often than better and an exact sign test gives p < 0.05; 6 worse and none better is the smallest result that can be flagged. The section ends with **Incomplete** if anything failed (naming any measure already flagged), else **Regression found** or **Nothing flagged**.

"Nothing flagged" does not mean the candidate is as good: a few dozen cases catch only large losses, so compare on every case you have. To see how repeatable a flag is, rerun with the same `--seed` (same cases, fresh answers and judging); another `--seed` also changes the cases. Neither shows what caused a flag.

One comparison is one run per eval group (data files), for example:

```bash
python manage.py rag_evaluation --bots syllabus --baseline openai/gpt-4o-mini --models openai/gpt-6-luna \
  --correctness-only --data-file test_json/evaluation_sets/account_tools.json \
  --max-concurrent 4 --output-file report.txt
```

A chatbot has a regression when any of its runs reports one.

To compare prompts too, give a side its prompt in a text file. The two sides can use the same model:

```bash
python manage.py rag_evaluation --bots syllabus --baseline openai/gpt-4o --models openai/gpt-4o \
  --baseline-prompt production.txt --candidate-prompt strict.txt --correctness-only
```

Without a prompt, a side uses the bot's own prompt, which locally is the one in code and may differ from production's LangSmith prompts; to compare with production, pass production's text as `--baseline-prompt`. The report prints each side's prompt source and a hash of its text.

For tutor, a text file replaces the `tutor_problem` prompt and must contain `{problem_statement}`. A JSON file can replace any of the tutor's prompts, by their LangSmith names (`tutor_problem`, `tutor_initial_assessment`, `tutor_assessment_*`, `tutor_intent_*`); the rest stay as they are, from LangSmith when `LANGSMITH_API_KEY` is set:

```bash
python manage.py rag_evaluation --bots tutor --baseline openai/gpt-4o --models openai/gpt-6-sol \
  --candidate-prompt strict.json --data-file <tutor cases>
```

Tutor cases can carry the saved conversation before the turn (`history`) and a Canvas problem set (`run_readable_id` and `problem_set_title` in `extra_init`) instead of an edX problem. TutoringQuality penalizes giving away the final answer, not hints that describe the method.

The eval sets in `test_json/evaluation_sets/` are one file per group: `qa_*.json` and `account_tools.json` (syllabus), `recommendation_questions.json`, `video_questions.json` (answers written from each video's transcript) and `tutor_problems.json`. The tutor messages there were written for the eval, not taken from learners, so they show the kinds of questions students ask rather than how they word them. TutoringQuality doesn't catch hints that give away the method, so read a sample of tutor replies against the solutions too.
