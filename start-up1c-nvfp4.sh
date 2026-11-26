#!/bin/bash
# rollback front: NVFP4 pack, no mtp, same dirs (kept 2026-11-26)
exec sed "s|MODEL=\$D/Inkling-2-Mini-GSQ-RCO-IQ3_XS.gguf|MODEL=\$D/Inkling-2-Mini-NVFP4-Q8_0.gguf|; s| --mtp \"\$MTP\"||; s|^export INK2_XSPLIT.*||" /data/up1c/start-up1c-iq3x.sh
