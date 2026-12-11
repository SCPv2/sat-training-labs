"""Prepare Samsung Object Storage inputs before starting any lesson container."""
from pathlib import Path
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import shlex
import sys
import uuid

from botocore.exceptions import ClientError

PROFILES = {"demo-main": "demo-main", "ynat": "ynat", "fashion": "fashion", "ynat-resume": "ynat"}
PART_BYTES = 64 * 1024 * 1024


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def emit(event, **values):
    print(json.dumps({"event": event, **values}, ensure_ascii=False), flush=True)


def object_location(uri):
    parsed = urlparse(uri)
    prefix = parsed.path.strip("/")
    if parsed.scheme != "s3" or not parsed.netloc or not prefix or parsed.query or parsed.fragment:
        raise ValueError("SAT_STORAGE_URI must be s3://bucket/input-prefix")
    if any(part in ("", ".", "..") for part in prefix.split("/")):
        raise ValueError("Invalid input prefix")
    return parsed.netloc, prefix


def head(client, bucket, key):
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
            return None
        raise


def valid_remote(client, bucket, key, expected):
    info = head(client, bucket, key)
    if info is None:
        return False
    if info["ContentLength"] != expected["size"]:
        raise ValueError("Existing input has a different size: " + key.rsplit("/", 1)[-1])
    if info.get("Metadata", {}).get("sha256") == expected["sha256"]:
        return True
    # Older prepared files may not have checksum metadata. Verify their bytes.
    value = hashlib.sha256()
    with client.get_object(Bucket=bucket, Key=key)["Body"] as body:
        for block in iter(lambda: body.read(8 * 1024 * 1024), b""):
            value.update(block)
    if value.hexdigest() != expected["sha256"]:
        raise ValueError("Existing input checksum differs: " + key.rsplit("/", 1)[-1])
    return True


def download_verified(url, path, expected):
    path = Path(path)
    if path.is_file():
        if path.stat().st_size == expected["size"] and digest(path) == expected["sha256"]:
            return path
        raise ValueError("Cached input checksum differs: " + path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial-" + uuid.uuid4().hex)
    headers = {"User-Agent": "sat-training-labs-input-bootstrap"}
    token = os.environ.get("HF_TOKEN")
    if token and urlparse(url).hostname == "huggingface.co":
        headers["Authorization"] = "Bearer " + token
    total = 0
    value = hashlib.sha256()
    try:
        with urlopen(Request(url, headers=headers), timeout=120) as response, temporary.open("wb") as stream:
            while block := response.read(8 * 1024 * 1024):
                total += len(block)
                if total > expected["size"]:
                    raise ValueError("Input exceeds expected size: " + path.name)
                stream.write(block)
                value.update(block)
        if total != expected["size"] or value.hexdigest() != expected["sha256"]:
            raise ValueError("Downloaded input checksum differs: " + path.name)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def publish_missing(client, bucket, key, path, expected):
    """Publish conditionally, including model files larger than a single PUT."""
    if valid_remote(client, bucket, key, expected):
        return False
    metadata = {"sha256": expected["sha256"]}
    upload_id = None
    try:
        if expected["size"] < PART_BYTES:
            with Path(path).open("rb") as stream:
                client.put_object(Bucket=bucket, Key=key, Body=stream,
                                  Metadata=metadata, IfNoneMatch="*")
        else:
            started = client.create_multipart_upload(Bucket=bucket, Key=key, Metadata=metadata)
            upload_id = started["UploadId"]
            def send_part(number):
                with Path(path).open("rb") as stream:
                    stream.seek((number - 1) * PART_BYTES)
                    chunk = stream.read(PART_BYTES)
                result = client.upload_part(Bucket=bucket, Key=key, UploadId=upload_id,
                                            PartNumber=number, Body=chunk)
                return {"PartNumber": number, "ETag": result["ETag"]}
            with ThreadPoolExecutor(max_workers=4) as pool:
                parts = list(pool.map(send_part, range(1, math.ceil(expected["size"] / PART_BYTES) + 1)))
            client.complete_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id,
                                             MultipartUpload={"Parts": parts}, IfNoneMatch="*")
            upload_id = None
    except ClientError as error:
        if error.response["Error"]["Code"] not in ("409", "412", "PreconditionFailed", "ConditionalRequestConflict"):
            raise
        # Another starter may have completed the same file. It must match.
        if not valid_remote(client, bucket, key, expected):
            raise
    finally:
        if upload_id is not None:
            client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
    if not valid_remote(client, bucket, key, expected):
        raise ValueError("Published input could not be verified")
    return True


def ensure_file(client, bucket, key, expected, source, cache):
    if valid_remote(client, bucket, key, expected):
        return False
    path = download_verified(source, Path(cache) / expected["sha256"], expected)
    return publish_missing(client, bucket, key, path, expected)


def prepare(profile, root_uri, client, catalog, cache):
    bucket, prefix = object_location(root_uri)
    dataset_name = PROFILES[profile]
    dataset = catalog["datasets"][dataset_name]
    revision = catalog["dataset_revision"]
    if not revision or len(revision) != 40:
        raise ValueError("Dataset revision must be an immutable commit")
    base = "https://raw.githubusercontent.com/" + catalog["repository"] + "/" + revision + "/"
    uploaded = reused = 0
    for name, expected in dataset["files"].items():
        suffix = "dataset/" + name if profile == "demo-main" else "bundle/" + ("image/" if profile == "fashion" else "text/") + name
        changed = ensure_file(client, bucket, prefix + "/" + suffix, expected,
                              base + quote(expected["path"], safe="/"), cache)
        uploaded += int(changed)
        reused += int(not changed)
    emit("dataset_ready", profile=profile, counts=dataset["counts"], uploaded=uploaded, reused=reused)
    model = catalog["model"]
    for name, expected in model["files"].items():
        source = "https://huggingface.co/" + model["id"] + "/resolve/" + model["revision"] + "/" + quote(name, safe="/")
        changed = ensure_file(client, bucket, prefix + "/model/" + name, expected, source, cache)
        uploaded += int(changed)
        reused += int(not changed)
    if profile == "demo-main":
        files = {"dataset/" + name: {k: expected[k] for k in ("size", "sha256")} for name, expected in dataset["files"].items()}
        files.update({"model/" + name: expected for name, expected in model["files"].items()})
        manifest = {"sources": {"dataset": dataset["source"], "model": {"repo": model["id"], "revision": model["revision"]}},
                    "counts": dataset["counts"], "seed": 42, "files": files}
        body = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
        path = Path(cache) / "demo-manifest.json"
        path.write_bytes(body)
        expected = {"size": len(body), "sha256": hashlib.sha256(body).hexdigest()}
        changed = publish_missing(client, bucket, prefix + "/manifest.json", path, expected)
        uploaded += int(changed)
        reused += int(not changed)
    report = {"profile": profile, "dataset": dataset_name, "model": model["id"],
              "uploaded": uploaded, "reused": reused, "ready": True}
    emit("inputs_ready", **report)
    return report


def analysis_arguments(command):
    if len(command) == 3 and Path(command[0]).name in ("bash", "sh") and command[1] in ("-c", "-lc"):
        return shlex.split(command[2])
    return command


def option(arguments, name):
    for index, argument in enumerate(arguments):
        if argument == name:
            return arguments[index + 1]
        if argument.startswith(name + "="):
            return argument.split("=", 1)[1]
    return None


def training_command(command):
    arguments = analysis_arguments(command)
    cleaned = []
    index = 0
    while index < len(arguments):
        value = arguments[index]
        if value == "--bootstrap-only":
            index += 1
        elif value in ("--storage-uri", "--s3-endpoint-url", "--s3-region", "--output-uri", "--checkpoint-uri"):
            if index + 1 >= len(arguments):
                raise ValueError("Missing value for " + value)
            index += 2
        elif any(value.startswith(flag + "=") for flag in ("--storage-uri", "--s3-endpoint-url", "--s3-region", "--output-uri", "--checkpoint-uri")):
            index += 1
        else:
            cleaned.append(value)
            index += 1
    if arguments != command:
        return [command[0], command[1], shlex.join(cleaned)]
    return cleaned


def utility_command(arguments):
    return not arguments or any(v in arguments for v in ("--help", "-h", "--version")) or (
        Path(arguments[0]).name.startswith("python") and len(arguments) > 1 and arguments[1] in ("-c", "-m"))


def main():
    command = sys.argv[1:]
    arguments = analysis_arguments(command)
    if utility_command(arguments):
        if command:
            os.execvp(command[0], command)
        return
    profile = os.environ["SAT_LAB_PROFILE"]
    if profile not in PROFILES:
        raise ValueError("Unknown training profile")
    root = (option(arguments, "--storage-uri") or os.environ.get("SAT_STORAGE_URI", "")).rstrip("/")
    object_location(root)
    # Use the existing Samsung Object Storage SDK configuration unchanged.
    sys.path.insert(0, "/work")
    from settings import configure_environment, configure_storage, s3_client
    configure_environment()
    configure_storage(option(arguments, "--s3-endpoint-url"), option(arguments, "--s3-region"))
    region = os.environ.get("SAT_S3_REGION")
    if region:
        os.environ["AWS_DEFAULT_REGION"] = region
    model_uri = root + "/model"
    bundle_uri = root + "/bundle"
    for flag, expected in (("--model-uri", model_uri), ("--bundle-uri", bundle_uri)):
        explicit = option(arguments, flag)
        if explicit and explicit.rstrip("/") != expected:
            raise ValueError(flag + " must use the shared SAT_STORAGE_URI root")
    os.environ.update(SAT_STORAGE_URI=root, INPUT_URI=root, SAT_MODEL_URI=model_uri, SAT_BUNDLE_URI=bundle_uri)
    run_id = uuid.uuid4().hex
    output_uri = option(arguments, "--output-uri") or os.environ.get("SAT_OUTPUT_URI") or root + "/runs/" + profile + "/" + run_id
    checkpoint_uri = option(arguments, "--checkpoint-uri") or os.environ.get("SAT_CHECKPOINT_URI") or root + "/checkpoints/" + profile + "/" + run_id
    os.environ.update(OUTPUT_URI=output_uri, SAT_OUTPUT_URI=output_uri, SAT_CHECKPOINT_URI=checkpoint_uri)
    catalog = json.loads(Path(__file__).with_name("catalog.json").read_text())
    cache = Path(os.environ.get("SAT_BOOTSTRAP_CACHE", "/work/.input-cache"))
    cache.mkdir(parents=True, exist_ok=True)
    prepare(profile, root, s3_client(), catalog, cache)
    if os.environ.get("SAT_BOOTSTRAP_ONLY") == "1" or "--bootstrap-only" in arguments:
        return
    emit("training_start", profile=profile)
    command = training_command(command)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
