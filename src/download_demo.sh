#!/bin/zsh
# Small footage set for a quick end-to-end test: two minutes from each of four walking tours
# (CC-BY, the same tours as download_clips.sh and download_more.sh), a few hundred MB in all.
# Bangkok is left out because YouTube shows no Creative Commons license on that tour.
# Run from the repository root. Clips land in data/demo/<city>/clip.mp4.
FF=$(.venv/bin/python -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")
START=${START:-1200}
END=${END:-1320}

fetch() {
  local city=$1 id=$2
  mkdir -p data/demo/$city
  .venv/bin/python -m yt_dlp --ffmpeg-location "$FF" -f 299 --no-warnings --no-playlist \
    --download-sections "*${START}-${END}" \
    --print-to-file "%(title)s | %(license)s | %(uploader)s | %(webpage_url)s" data/demo/$city/source.txt \
    -o "data/demo/$city/clip.%(ext)s" "https://www.youtube.com/watch?v=$id"
}

fetch venice fGX0Te6pFvk &
fetch istanbul mA9lYWyXMYU &
fetch stockholm Jr9x-RB4E1U &
fetch zurich _NmYvuEILw4 &
wait
ls -la data/demo/*/
cat data/demo/*/source.txt
