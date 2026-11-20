# Copilot instructions

- Treat files on network-mounted or SMB filesystems such as `/Volumes/photo-archive`
  as retrieval-only during experimental, batch, or ML work. First copy the needed
  assets to local storage, then run repeated reads, decoding, extraction, or
  inference against the local copies. Never parallelize heavy processing directly
  against the SMB archive.
