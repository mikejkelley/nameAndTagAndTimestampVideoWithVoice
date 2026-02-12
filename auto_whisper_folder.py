import whisper
import os
import re
import subprocess
import sys
import json

# --- CONFIG ---
MODEL_SIZE = "base"   # tiny, base, small, medium, large
WORDS_AFTER_KEYWORD = 5
KEYWORDS = ["title", "tags"]
PHRASE_ALERT = "whoa cool"
VIDEO_EXTENSIONS = [".mp4", ".mkv"]
# -----------------

def sanitize_filename(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s-]', '', text)
    text = re.sub(r'\s+', '-', text.strip())
    return text

def get_unique_filename(path):
    base, ext = os.path.splitext(path)
    counter = 2
    new_path = path
    while os.path.exists(new_path):
        new_path = f"{base}-{counter}{ext}"
        counter += 1
    return new_path

def extract_keywords(transcript, keyword):
    words = transcript.lower().split()
    for i, word in enumerate(words):
        if word == keyword:
            extracted = words[i+1:i+1+WORDS_AFTER_KEYWORD]
            return " ".join(extracted)
    return None

def find_phrase_timestamps(segments, phrase):
    hits = []
    phrase_lower = phrase.lower()
    for seg in segments:
        if phrase_lower in seg['text'].lower():
            hits.append(f"{phrase} @ {seg['start']:.2f}-{seg['end']:.2f}s")
    return hits

def write_mp4_metadata(video_path, title, tags, comments):
    temp_file = video_path + ".temp.mp4"
    metadata_args = []
    if title:
        metadata_args.extend(["-metadata", f"title={title}"])
    if tags:
        metadata_args.extend(["-metadata", f"keywords={tags}"])
    if comments:
        metadata_args.extend(["-metadata", f"comment={comments}"])
    
    command = ["ffmpeg", "-i", video_path] + metadata_args + ["-c", "copy", temp_file]
    subprocess.run(command, check=True)
    os.replace(temp_file, video_path)

def write_mkv_metadata(video_path, title, tags, comments):
    xml = "<Tags><Tag><Targets><TargetTypeValue>50</TargetTypeValue></Targets>"
    if title:
        xml += f"<Simple><Name>TITLE</Name><String>{title}</String></Simple>"
    if tags:
        xml += f"<Simple><Name>TAGS</Name><String>{tags}</String></Simple>"
    if comments:
        xml += f"<Simple><Name>COMMENT</Name><String>{comments}</String></Simple>"
    xml += "</Tag></Tags>"

    xml_file = "temp_tags.xml"
    with open(xml_file, "w", encoding="utf-8") as f:
        f.write(xml)
    
    subprocess.run(["mkvpropedit", video_path, "--tags", "all:" + xml_file], check=True)
    os.remove(xml_file)

def process_video(model, video_path):
    print(f"\nProcessing {video_path} ...")
    result = model.transcribe(video_path, word_timestamps=True)
    transcript = result["text"]
    segments = result["segments"] if "segments" in result else []

    extracted_title = extract_keywords(transcript, "title") or ""
    extracted_tags = extract_keywords(transcript, "tags") or ""
    whoa_hits = find_phrase_timestamps(segments, PHRASE_ALERT)
    comments = "; ".join(whoa_hits) if whoa_hits else ""

    # Rename file using title
    if extracted_title:
        filename_base = sanitize_filename(extracted_title)
        directory = os.path.dirname(video_path)
        ext = os.path.splitext(video_path)[1]
        new_path = os.path.join(directory, filename_base + ext)
        new_path = get_unique_filename(new_path)
        os.rename(video_path, new_path)
        video_path = new_path
        print(f"Renamed video to: {video_path}")

    # Embed metadata
    ext_lower = os.path.splitext(video_path)[1].lower()
    if ext_lower == ".mp4":
        write_mp4_metadata(video_path, extracted_title, extracted_tags, comments)
    elif ext_lower == ".mkv":
        write_mkv_metadata(video_path, extracted_title, extracted_tags, comments)
    else:
        print("Unsupported video format for metadata embedding.")

    # Write sidecar JSON
    json_data = {
        "title": extracted_title,
        "tags": extracted_tags,
        "whoa_cool": whoa_hits
    }
    json_path = os.path.splitext(video_path)[0] + ".json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2)
    print(f"Created sidecar JSON: {json_path}")

def main(folder_path):
    if not os.path.exists(folder_path):
        print("Folder not found.")
        return

    print("Loading Whisper model...")
    model = whisper.load_model(MODEL_SIZE)

    # Scan folder
    files = [os.path.join(folder_path, f) for f in os.listdir(folder_path)
             if os.path.splitext(f)[1].lower() in VIDEO_EXTENSIONS]

    if not files:
        print("No video files found.")
        return

    for video_path in files:
        try:
            process_video(model, video_path)
        except Exception as e:
            print(f"Error processing {video_path}: {e}")

    print("\nAll videos processed.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python auto_whisper_folder.py path_to_folder")
    else:
        main(sys.argv[1])