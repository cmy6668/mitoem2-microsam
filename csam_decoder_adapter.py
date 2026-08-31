import torch
from csam_modules import CSAM


class CSAMDecoderAdapter(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__()

        self.base = decoder.base
        self.out_conv = decoder.out_conv
        self.deconv_out = decoder.deconv_out
        self.decoder_head = decoder.decoder_head
        self.final_activation = decoder.final_activation
        self.postprocess_masks = decoder.postprocess_masks
        self.decoder = decoder.decoder

        self.deconv1 = decoder.deconv1
        self.deconv2 = decoder.deconv2
        self.deconv3 = decoder.deconv3
        self.deconv4 = decoder.deconv4

        # Original CSAM at three decoder scales.
        # Batch dimension here represents 5 neighboring z-slices.
        self.csam_z9 = CSAM(
            num_slices=5,
            num_channels=512,
            uncertainty=False,
        )
        self.csam_z6 = CSAM(
            num_slices=5,
            num_channels=256,
            uncertainty=False,
        )
        self.csam_z3 = CSAM(
            num_slices=5,
            num_channels=128,
            uncertainty=False,
        )

    def forward_features(self, embeddings):
        # embeddings: [5, 256, 64, 64]
        z12 = embeddings

        z9 = self.deconv1(z12)
        z6 = self.deconv2(z9)
        z3 = self.deconv3(z6)
        z0 = self.deconv4(z3)

        z9 = self.csam_z9(z9)
        z6 = self.csam_z6(z6)
        z3 = self.csam_z3(z3)

        updated_from_encoder = [z9, z6, z3]

        x = self.base(z12)
        x = self.decoder(
            x,
            encoder_inputs=updated_from_encoder,
        )

        x = self.deconv_out(x)
        x = torch.cat([x, z0], dim=1)
        x = self.decoder_head(x)
        x = self.out_conv(x)

        if self.final_activation is not None:
            x = self.final_activation(x)

        return x
