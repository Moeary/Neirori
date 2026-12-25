# Neirori V1 model card

**Author** Moeary · **Languages** Mandarin and English · **Output** 24 kHz mono · **Weights** CC BY-NC 4.0 · **Code** Apache-2.0

Neirori converts a target script and a single short reference recording into speech. No transcript of the recording is supplied. Base is the 16-step server and fine-tuning model. Small and Tiny share a waveform decoder and run on the client. The default is Small at four steps. Tiny can trade some clarity for speed at two steps.

The bilingual supervision pool spans 4,366.78 hours, approximately 2.33 million cross-utterance pairs and 98,720 speaker identities. Identities include automatic clusters, not individually verified speakers. Sources include Emilia and Emilia-YODAS, AISHELL-3 and LibriTTS-R. The original acoustic line was trained from scratch. The bilingual extension continued from that model. The students and compact vocoder use trained teachers. See NOTICE for the upstream terms. No evaluation set is a training or calibration source.

Use clean, authorized recordings with a single foreground voice. Accent transfer and pronunciation of names or unusual symbols are imperfect. Long-form synthesis may change intonation across cuts. Small and especially Tiny can smooth speaker detail. Cross-language speaker similarity tends to be lower. A short clip cannot establish identity or consent. Do not treat similarity scores as a verification system.

Use is limited to noncommercial contexts under the attached terms. Do not impersonate a speaker, mislead listeners or solicit financial or personal information using cloned speech. Obtain rights for the input, the voice and any downstream distribution. Disclose generated audio. The model does not enforce these obligations.

See the accompanying benchmark report for the exact scorer variants, confidence intervals and mixed-precision results. No guarantee of performance on a particular browser or speaker is made.
