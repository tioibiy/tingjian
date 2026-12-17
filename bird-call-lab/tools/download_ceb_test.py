"""Download and verify the official CEB external soundscapes; do not evaluate.

All constants were checked against https://zenodo.org/api/records/21821133.
The shared bounded downloader permits at most four concurrent HTTP ranges.
"""
import download_ceb_archive as bounded_download

bounded_download.URL = "https://zenodo.org/records/21821133/files/test_soundscape.tar.gz?download=1"
bounded_download.SIZE = 489812822
bounded_download.MD5 = "82596a26bafe944c70d8789bf7456ead"

if __name__ == "__main__":
    bounded_download.main()
