# Inkling-2-Mini on the AMD Instinct MI50

This Go service runs the Inkling-2-Mini text model on one 32 GiB MI50.
The container reads the model weights from a host directory.
Docker publishes the HTTP API on port 16001.

- [Operator handover](docs/INKLING-HANDOVER.md)
- [Deployment and recovery](docs/INKLING-DEPLOYMENT.md)

## Function calls

Send function definitions in the `tools` array of `POST /v1/chat/completions`.
Use `tool_choice` to select `auto`, `none`, `required`, or a named function.
Set `parallel_tool_calls` to `false` to receive at most one call per response.

Read calls from `message.tool_calls`. For streaming, read `delta.tool_calls` and use its `index`.
The service emits each call after the model completes its JSON arguments.
Execute the function in the client.
Append the assistant message and a `tool` message with the matching `tool_call_id` and result.
Send the full history for the next turn.
