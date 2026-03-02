#!/usr/bin/env python3
"""
Deploy the Yiddish TTS model to RunPod as a serverless GPU endpoint.

Requirements:
  1. Set RUNPOD_API_KEY environment variable
  2. Push Docker image to a registry (Docker Hub, GHCR, etc.)
  3. Run this script to create the endpoint

Usage:
  export RUNPOD_API_KEY="your-api-key-here"
  python deploy_runpod.py --docker-image your-registry/yiddish-tts:latest

RunPod GPU Options (recommended for MMS-TTS 83M model):
  - NVIDIA RTX A4000 (16 GB) - cheapest, sufficient for inference
  - NVIDIA RTX 3090 (24 GB)  - good balance of cost and speed
  - NVIDIA A100 (40/80 GB)   - fastest, best for training + inference

The MMS-TTS model is small (83M params) and runs efficiently on any GPU.
Even a 16 GB GPU is more than enough for inference.
"""

import argparse
import json
import os
import sys
import time

import requests

RUNPOD_API_URL = "https://api.runpod.io/v2"
RUNPOD_GRAPHQL_URL = "https://api.runpod.io/graphql"


def get_api_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        print("ERROR: RUNPOD_API_KEY environment variable is not set.")
        print()
        print("To get an API key:")
        print("  1. Go to https://www.runpod.io/")
        print("  2. Create an account")
        print("  3. Navigate to Settings -> API Keys")
        print("  4. Create a new API key")
        print("  5. Export it: export RUNPOD_API_KEY='your-key-here'")
        sys.exit(1)
    return key


def create_serverless_endpoint(
    api_key: str,
    docker_image: str,
    endpoint_name: str = "yiddish-tts",
    gpu_type: str = "NVIDIA RTX A4000",
    min_workers: int = 0,
    max_workers: int = 1,
    idle_timeout: int = 300,
) -> dict:
    """Create a RunPod serverless endpoint."""

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    # Create serverless endpoint via GraphQL API
    mutation = """
    mutation createEndpoint($input: EndpointInput!) {
        saveEndpoint(input: $input) {
            id
            name
            templateId
            gpuIds
            workersMin
            workersMax
            idleTimeout
        }
    }
    """

    variables = {
        "input": {
            "name": endpoint_name,
            "templateId": None,
            "dockerImage": docker_image,
            "gpuIds": gpu_type,
            "workersMin": min_workers,
            "workersMax": max_workers,
            "idleTimeout": idle_timeout,
            "env": [
                {"key": "MODEL_PATH", "value": "facebook/mms-tts-ydd"},
                {"key": "PORT", "value": "8000"},
            ],
            "ports": "8000/http",
            "volumeInGb": 20,
        }
    }

    response = requests.post(
        RUNPOD_GRAPHQL_URL,
        headers=headers,
        json={"query": mutation, "variables": variables},
        timeout=30,
    )
    response.raise_for_status()
    result = response.json()

    if "errors" in result:
        print(f"GraphQL errors: {json.dumps(result['errors'], indent=2)}")
        return {}

    endpoint_data = result.get("data", {}).get("saveEndpoint", {})
    return endpoint_data


def create_pod(
    api_key: str,
    docker_image: str,
    pod_name: str = "yiddish-tts",
    gpu_type: str = "NVIDIA RTX A4000",
    gpu_count: int = 1,
    volume_gb: int = 20,
    container_disk_gb: int = 20,
) -> dict:
    """Create a RunPod GPU pod (alternative to serverless)."""

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    mutation = """
    mutation createPod($input: PodFindAndDeployOnDemandInput!) {
        podFindAndDeployOnDemand(input: $input) {
            id
            name
            desiredStatus
            imageName
            machineId
            machine {
                podHostId
            }
        }
    }
    """

    variables = {
        "input": {
            "name": pod_name,
            "imageName": docker_image,
            "gpuTypeId": gpu_type,
            "gpuCount": gpu_count,
            "volumeInGb": volume_gb,
            "containerDiskInGb": container_disk_gb,
            "ports": "8000/http,22/tcp",
            "env": [
                {"key": "MODEL_PATH", "value": "facebook/mms-tts-ydd"},
                {"key": "PORT", "value": "8000"},
            ],
        }
    }

    response = requests.post(
        RUNPOD_GRAPHQL_URL,
        headers=headers,
        json={"query": mutation, "variables": variables},
        timeout=30,
    )
    response.raise_for_status()
    result = response.json()

    if "errors" in result:
        print(f"GraphQL errors: {json.dumps(result['errors'], indent=2)}")
        return {}

    pod_data = result.get("data", {}).get("podFindAndDeployOnDemand", {})
    return pod_data


def main():
    parser = argparse.ArgumentParser(description="Deploy Yiddish TTS to RunPod")
    parser.add_argument(
        "--docker-image", type=str, required=True,
        help="Docker image to deploy (e.g., your-registry/yiddish-tts:latest)",
    )
    parser.add_argument(
        "--name", type=str, default="yiddish-tts",
        help="Endpoint/pod name",
    )
    parser.add_argument(
        "--gpu-type", type=str, default="NVIDIA RTX A4000",
        help="GPU type to use",
    )
    parser.add_argument(
        "--mode", type=str, choices=["serverless", "pod"], default="pod",
        help="Deployment mode: serverless (auto-scale) or pod (always-on)",
    )
    parser.add_argument(
        "--max-workers", type=int, default=1,
        help="Max workers for serverless mode",
    )
    args = parser.parse_args()

    api_key = get_api_key()

    print("=" * 60)
    print("Deploying Yiddish TTS to RunPod")
    print("=" * 60)
    print(f"  Docker image: {args.docker_image}")
    print(f"  GPU type:     {args.gpu_type}")
    print(f"  Mode:         {args.mode}")
    print(f"  Name:         {args.name}")
    print()

    if args.mode == "serverless":
        result = create_serverless_endpoint(
            api_key,
            args.docker_image,
            endpoint_name=args.name,
            gpu_type=args.gpu_type,
            max_workers=args.max_workers,
        )
        if result:
            endpoint_id = result.get("id")
            print(f"Serverless endpoint created!")
            print(f"  Endpoint ID:  {endpoint_id}")
            print(f"  API URL:      {RUNPOD_API_URL}/{endpoint_id}/run")
            print()
            print("Usage:")
            print(f"  curl -X POST {RUNPOD_API_URL}/{endpoint_id}/run \\")
            print(f"    -H 'Authorization: Bearer $RUNPOD_API_KEY' \\")
            print(f"    -H 'Content-Type: application/json' \\")
            print(f"    -d '{{\"input\": {{\"text\": \"שלום וועלט\"}}}}'")
    else:
        result = create_pod(
            api_key,
            args.docker_image,
            pod_name=args.name,
            gpu_type=args.gpu_type,
        )
        if result:
            pod_id = result.get("id")
            print(f"Pod created!")
            print(f"  Pod ID:       {pod_id}")
            print(f"  Status:       {result.get('desiredStatus')}")
            print()
            print("The pod is starting up. Once ready, the API will be available at:")
            print(f"  https://{pod_id}-8000.proxy.runpod.net")
            print()
            print("Usage:")
            print(f"  curl -X POST https://{pod_id}-8000.proxy.runpod.net/tts \\")
            print(f"    -H 'Content-Type: application/json' \\")
            print(f"    -d '{{\"text\": \"שלום וועלט\"}}' \\")
            print(f"    --output output.wav")
            print()
            print("Monitor pod status at: https://www.runpod.io/console/pods")

    if not result:
        print("\nDeployment failed. Please check:")
        print("  1. Your RUNPOD_API_KEY is valid")
        print("  2. Your Docker image is accessible from RunPod")
        print("  3. You have sufficient RunPod credits")
        print()
        print("Manual deployment steps:")
        print("  1. Go to https://www.runpod.io/console/pods")
        print("  2. Click 'Deploy' -> 'GPU Pod'")
        print(f"  3. Select GPU: {args.gpu_type}")
        print(f"  4. Set Docker image: {args.docker_image}")
        print("  5. Set exposed port: 8000")
        print("  6. Click 'Deploy On-Demand'")
        sys.exit(1)


if __name__ == "__main__":
    main()
