# Cloud deployment

The Cloudflare Worker serves the compiled UI and forwards authorised job requests to a private Modal ASGI function. Keep the local Compose server on loopback. The cloud files are excluded from the local Docker build.

## Limits and lifetime

- Set an absolute end time with an explicit offset in `wrangler.jsonc`. Access ends exactly at `DEMO_END`, including existing sessions. Requests already in progress can finish. The Worker and the Modal deployment remain provisioned until manually removed.
- There is no cumulative analysis quota. A global lock allows one analysis at a time. It renews during uploads and progress checks and clears on close or when its five-minute lease expires. The app sets no maximum file size, duration or total frame count. The browser sends up to 16 MiB per request to fit [Cloudflare request limits](https://developers.cloudflare.com/workers/platform/limits/). Each part must match the session, job, settings, byte offset and declared total. Only the final part starts analysis.
- Five failed password attempts per IP in one minute block further logins for the rest of that window. Login cookies last up to 24 hours. Changing the password invalidates existing sessions. The Durable Object stores short-lived access hashes and job lock metadata. It never receives uploaded video bytes or results.
- Modal uses one L40S with 4 CPU cores and 12 GiB of memory. It can scale to zero. A container restart loses the job. The application sets no processing deadline in production. Longer videos consume more GPU time and RAM and can fail if the server or browser runs out of memory. Startup, individual model calls and idle time may add billable time. Configure workspace budgets in Modal before deployment.
- Upload progress measures bytes sent by the browser. Waiting for the GPU and loading results use indeterminate indicators. The frame count for tracking is estimated from duration and frame rate when the video has no frame count. The measurement phase uses the actual decoded frame count.
- The browser requests `application/vnd.ubms.review` on the job URL. The response starts with newline-delimited JSON updates. For long jobs the client reconnects every minute during processing to stay within the [Modal HTTP timeout](https://modal.com/docs/guide/webhook-timeouts/). The final line contains the byte lengths of the preview MP4, mask ZIP and results JSON, followed by those files in that order. This keeps downloads on the container that owns the job. If the connection drops, the browser tries polling the same job and fetching its files without resubmitting the clip.
- `UBMS_REVIEW_ONLY=1` keeps just the preview, mask archive and JSON used by the browser. Pending masks use one bit per pixel or PNG compression when the estimated packed masks exceed 512 MiB. The local Docker build still produces the annotated video and CSV exports.
- The Worker handles the UI heartbeat locally. Only a real job verifies the GPU path. Unauthenticated requests to the Modal URL must fail before starting a container.

## Deployment from PowerShell

The GPU origin uses TensorRT 10.9 with FP16 enabled and batches of eight frames. Modal builds the three plans in a cached GPU image layer. The first build or a model change can take several minutes and consumes GPU credits. Tracking and measurements stay in frame order. The YOLO branches use PyTorch when the letterboxed input dimensions differ from their compiled profiles. U-Net has a fixed 960 × 960 input. See [benchmark details](BENCHMARK.md).

For a backend-only release, run the preflight below and check that no job is active on the current deployment. Record its version with `python -m modal app history ubms-demo`. Deploy the same Modal app and API name to retain the existing origin and Cloudflare configuration.

```powershell
.\.venv\Scripts\python.exe -m modal run cloud/preflight.py
.\.venv\Scripts\python.exe -m modal deploy cloud/modal_app.py
```

The private preflight uses 16∶9, 4∶3 and partial batches. Each result reports the actual per-network frame counts in `inference.execution` for that job. The local Docker settings remain unchanged.

## Initial setup

Use Python 3.11 with the Modal CLI, Node.js 22 and Wrangler. Authenticate with both providers. Check the custom domain and deadline before publishing to a different account. From the repository root, run these commands with the correct Modal profile selected.

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
wrangler.cmd deploy --dry-run
.\.venv\Scripts\python.exe -m modal deploy cloud/modal_app.py
```

Create a dedicated Modal **Proxy Token** for this demo. If the token is scoped, grant it access to the environment hosting the API. Check that the private health endpoint returns HTTP 200 with the token and HTTP 401 without it.

Use a private temporary JSON file outside the repository with keys `MODAL_URL` (the HTTPS origin without a trailing slash), `MODAL_KEY`, `MODAL_SECRET` and `DEMO_PASSWORD` (at least 16 random characters). Never put credentials in frontend variables, command arguments, screenshots or version control. Set `$secretFile` to the private file path and publish with `wrangler.cmd deploy --secrets-file $secretFile`. Remove the temporary secrets file after successful transfer. Wrangler preserves existing secrets on later deployments. Rotate the shared password using `wrangler.cmd secret put DEMO_PASSWORD`.

Check that the root shows the password form, unauthenticated API requests fail and a short video can be analysed. For local gateway tests install Miniflare 4 and run `node tests/cloud.cjs`. These tests use a fake origin.

After building the frontend, run `node tests/progress.cjs` with Playwright Chromium installed. To use an existing Edge installation, first set `$env:BROWSER_CHANNEL='msedge'`. The test uses a local server and a throttled browser upload without spending GPU credits.

## Live verification

Run `node tests/live.cjs --live` from the repository root with Playwright installed under `frontend`. Set `UBMS_DEMO_PASSWORD_FILE` to a private file outside the repository containing the password, and `UBMS_TEST_PYTHON` to a Python executable with the local inference dependencies. The test logs in at `https://ubms.faridsharby.dev`, processes two generated clips, verifies the actual GPU execution counters, tests playback and checks that both sessions close. Add `--large` to test a single generated 31-second, 930-frame MP4 padded to 105 MiB. This check uses the live analysis slot and GPU credits.

## Shutdown

To close the demo early, set the deadline in the past and redeploy the Worker. Stop the ubms-demo app in Modal, revoke its dedicated Proxy Token and remove the Cloudflare Worker and custom domain when no longer needed. Check Usage & Billing after shutdown.
