import boto3
from botocore.config import Config
import os


def _get_s3_client():
    return boto3.client(
        "s3",
        endpoint_url=os.getenv("R2_ENDPOINT_URL"),
        aws_access_key_id=os.getenv("R2_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("R2_SECRET_ACCESS_KEY"),
        config=Config(signature_version="s3v4"),
        region_name="auto",
    )


def generate_doc_link(doc_type: str, expires_in=3600) -> str:
    """Generate a presigned download URL for a template PDF on R2."""
    s3 = _get_s3_client()
    bucket = os.getenv("R2_BUCKET_NAME", "pdf-storage")
    return s3.generate_presigned_url(
        "get_object",
        Params={
            "Bucket": bucket,
            "Key": f"{doc_type}.pdf",
            "ResponseContentDisposition": f'attachment; filename="{doc_type}.pdf"',
        },
        ExpiresIn=expires_in,
    )
