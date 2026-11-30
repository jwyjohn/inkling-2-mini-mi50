# Deploy the Go service

## Requirements

Use a Linux host with a 32 GiB AMD Instinct MI50 and the AMDGPU driver.
Install Docker Engine and Docker Compose.
The host needs read access to the release archive.
The container needs read access to the model files and write access to the GPU devices.
The HTTP service accepts requests on all IPv4 interfaces without authentication.

## Install from the local archive

Use this procedure on a host with an empty installation directory.
Use one Bash shell for all commands.

1. Set the installation and archive paths.

   ```bash
   base=/home/jwyjohn/llama-dev
   archive="$base/archives/2026-11-30-inkling-go"
   app="$base/inkling-2-mini"
   ```

2. Verify the release files and the model archive.

   ```bash
   (cd "$archive/release" && sha256sum -c RELEASE-SHA256SUMS)
   (cd "$archive" && sha256sum -c MODEL-ARCHIVE.sha256)
   ```

3. Restore the release source.

   ```bash
   git clone --branch inkling-2-mini "$archive/release/inkling-2-mini.bundle" "$app"
   git -C "$app" checkout --detach inkling-go-mi50-20261130
   ```

4. Restore the model files.

   ```bash
   tar --zstd -xf "$archive/inkling-go-model.tar.zst" -C "$base"
   (cd "$app/models/kfd-channel" && sha256sum -c "$archive/release/MODEL-SHA256SUMS")
   ```

5. Load the release image.

   ```bash
   docker image load -i "$archive/release/inkling-2-mini-go.tar"
   ```

## Start the service

1. Open the installation directory.

   ```bash
   cd /home/jwyjohn/llama-dev/inkling-2-mini
   ```

2. Set the GPU device groups for this host.

   ```bash
   export INKLING_RENDER_GID=$(stat -c %g /dev/kfd)
   export INKLING_VIDEO_GID=$(stat -c %g /dev/dri/card0)
   ```

3. Set `INKLING_MODEL_DIR` if the model files are in a different directory.

   The default directory is `./models/kfd-channel`. It contains `plan.json`, `tensors.bin`, and tokenizer files.

4. Start the container.

   ```bash
   docker compose up -d
   ```

5. Wait for the model to load.

   ```bash
   curl --fail --silent --show-error --retry 60 --retry-connrefused --retry-all-errors \
     --retry-delay 2 --max-time 3 --retry-max-time 150 \
     --output /dev/null --write-out '%{http_code}\n' http://127.0.0.1:16001/health
   ```

   HTTP status 200 indicates that the service can accept requests.

6. Check the model ID.

   ```bash
   curl -fsS http://127.0.0.1:16001/v1/models
   ```

7. Send one chat request.

   ```bash
   curl -fsS http://127.0.0.1:16001/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{"model":"thinkingmachines/Inkling-2-Mini","messages":[{"role":"user","content":"What is 13 + 29? Answer with the number only."}],"temperature":0,"reasoning_effort":"none","max_tokens":128}'
   ```

   Check `choices[0].message.content` for the answer `42`.
   Use the host address in place of `127.0.0.1` on a remote client.

## Service controls

Run these commands from the installation directory.

| Task | Command |
| --- | --- |
| Read the last 30 log lines | `docker compose logs --tail 30 go` |
| Check the published socket | `docker compose port go 8000` |
| Restart the service | `docker compose restart go` |
| Stop the service | `docker compose stop go` |
| Start the service again | `docker compose up -d` |

If the health check fails, read the container log.
For a permission error, check the device groups and the model file permissions.
For a missing model file, check the source directory in `docker compose config`.
A container restart removes the in-memory conversation cache.

## Build an image from source

Use Go 1.27 with the code objects in the release.
Run these commands from the installation directory.

1. Build the executable.

   ```bash
   ./build.sh
   ```

2. Build the image from the executable directory.

   ```bash
   docker build -f cmd/inkling-2-mini/Dockerfile -t local/inkling-2-mini:go-mi50 dist
   ```

3. Use the start procedure to deploy the image.
