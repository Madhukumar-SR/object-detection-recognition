# VisionScope rebuild — 29 December 2026

UI implementation: `9e18bb7dcbf9b8f8966363656a63f8510b9f5a95` on `visionscope-v2`, the branch configured on the existing visionscope-intelligence-v2 Render service.

## Changes
Large optical workspace, graphite/lime identity, separate track inspector and session signals. Confidence/class display filters, camera facing selection, round-trip latency, response-rate estimate and aggregate session JSON export. Existing YOLOv8/ByteTrack server, tracks, heatmap and zone counts retained. Camera frames are sent to server; no recording functionality added. Timeout and error handling improved. No claims of measured accuracy.

## Reference research
Roboflow Supervision (track annotations and line/zone counting, https://supervision.roboflow.com/); CVAT (video track review, https://docs.cvat.ai/docs/getting_started/overview/); Frigate (zone semantics, https://docs.frigate.video/configuration/zones/); Axis Object Analytics (line crossing, https://www.axis.com/products/axis-object-analytics). Two more reference comparisons remain outstanding. Original interface design, not copied.

## Checks
Inline JavaScript compiled and all referenced static element IDs were present. Four pure class/confidence filter assertions passed. Browser camera permissions, WebSocket inference, mobile layout, server load and deployed revision remain unverified. No paid changes. Main and other deployment branches not modified in this pass.
