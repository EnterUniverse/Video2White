# Third-party notices

The [project license](LICENSE) covers original Video2White code and documentation. The following components have separate terms.

| Component | Use | Source and terms |
|---|---|---|
| CineRecon | Bundled English L1 Proxy prompt, extended at runtime with the Video2White Blender interface. | [Original prompt at the pinned revision](https://github.com/Unc1eW4ng/CineRecon/blob/1d850319c9cfcafca92c87a0a279edff4758f468/prompts/reconstruction/en/L1.txt) · [Bundled MIT notice](src/prompts/LICENSE) |
| MonST3R | External pointmap inference backend. The installation guide pins the code and checkpoint, and the checkout pins CroCo. | [Code](https://github.com/Junyi42/monst3r/tree/574cc77ad278bad582f470e5382624e01f8769a7) · [CC BY-NC-SA 4.0 notice](https://github.com/Junyi42/monst3r/blob/574cc77ad278bad582f470e5382624e01f8769a7/LICENSE) · [Checkpoint](https://huggingface.co/Junyi42/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt/tree/1ea2a9eade23a10898ec73be3fd44b5aa4ea0255) |
| SAM 2.1 Hiera Tiny | External video segmentation weights loaded through Transformers. | [Pinned model](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5) · [Model card, Apache-2.0](https://huggingface.co/facebook/sam2.1-hiera-tiny) |

Blender, FFmpeg, the coding-model client and Python libraries are installed separately. Access to the coding model is provided through the user's own account.
