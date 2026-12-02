"""Mask-content duplicate proposals for crops found near each other.

Each accepted mask gets a perceptual hash plus ORB keypoints (``features``).
When a crop is committed, nearby crops in the same area are compared
(``verify``: pHash distance, then a homography over matched keypoints) and
plausible pairs are recorded in ``crawler.duplicate_pairs`` for human review
(``register``). Nothing is ever deleted or merged automatically, and a global
pHash match or proximity alone is never treated as proof of a duplicate.
"""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image
from psycopg.types.json import Jsonb


def features(png: bytes) -> dict:
    """Compute the JSON-serialisable dedup signature for a normalized mask PNG."""
    with Image.open(BytesIO(png)) as im:
        gray = np.asarray(im.convert("L"))
    gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_NEAREST)
    small = cv2.dct(cv2.resize(gray, (32, 32)).astype(np.float32))[:8, :8].flatten()[1:]
    phash = sum(int(v) << i for i, v in enumerate(small > np.median(small)))
    kp, desc = cv2.ORB_create(nfeatures=800, edgeThreshold=8).detectAndCompute(gray, None)
    return {
        "phash": str(phash),
        "points": [list(k.pt) for k in kp],
        "descriptors": desc.tolist() if desc is not None else [],
        "mask_png": None,
    }


def verify(a: dict, b: dict) -> dict:
    """Compare two ``features`` signatures and return the evidence as a dict.

    ``verified`` is True only when a geometrically consistent homography
    explains enough keypoint matches.
    """
    distance = (int(a["phash"]) ^ int(b["phash"])).bit_count()
    if distance > 12 or min(len(a["points"]), len(b["points"])) < 20:
        return {"verified": False, "phash_distance": distance}
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(
        np.array(a["descriptors"], np.uint8), np.array(b["descriptors"], np.uint8), k=2
    )
    matches = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.7 * p[1].distance]
    # Keep distinct train descriptors only, so one keypoint cannot vouch for many.
    unique, seen = [], set()
    for match in sorted(matches, key=lambda m: m.distance):
        if match.trainIdx not in seen:
            unique.append(match)
            seen.add(match.trainIdx)
    if len(unique) < 20:
        return {"verified": False, "matches": len(unique), "phash_distance": distance}
    src = np.array([a["points"][m.queryIdx] for m in unique], np.float32)
    dst = np.array([b["points"][m.trainIdx] for m in unique], np.float32)
    homography, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
    if homography is None or inlier_mask is None:
        return {"verified": False, "phash_distance": distance}
    good = inlier_mask.flatten().astype(bool)
    coverage = min(cv2.contourArea(cv2.convexHull(src[good])), cv2.contourArea(cv2.convexHull(dst[good]))) / (256**2)
    # Reject degenerate or strongly sheared/mirrored transforms.
    values = np.linalg.svd(homography[:2, :2], compute_uv=False)
    verified = (
        int(good.sum()) >= 20
        and float(good.mean()) >= 0.75
        and coverage >= 0.2
        and np.linalg.det(homography[:2, :2]) > 0
        and values[0] / max(values[-1], 1e-6) < 2.5
    )
    return {
        "verified": bool(verified),
        "inliers": int(good.sum()),
        "coverage": float(coverage),
        "phash_distance": distance,
    }


def register(conn, crop_id: str, source: dict, mask_features: dict | None, area_id, *, exclude_ids=()) -> None:
    """Queue review pairs between a new crop and nearby existing crops (within 75 m)."""
    if mask_features is None:
        return
    # Serialize nearby inserts within an area while verifying, avoiding concurrent
    # canonical creation races. No source/crop data is deleted on a match.
    conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,7))", (area_id,))
    neighbors = conn.execute(
        """SELECT c.id,c.dedup_features,s.sequence_id,s.captured_at
        FROM crawler.crops c JOIN crawler.runs r ON r.task_id=c.task_id
        JOIN crawler.sources s ON s.area_id=%s AND s.image_id=r.image_id
        WHERE c.mask_accepted AND c.duplicate_of IS NULL AND c.id<>%s AND c.dedup_features IS NOT NULL
        AND NOT (c.id = ANY(%s::text[]))
        AND ST_DWithin(s.location,ST_SetSRID(ST_MakePoint(%s,%s),4326)::geography,75)
        ORDER BY c.id LIMIT 100""",
        (area_id, crop_id, list(exclude_ids), *source["metadata"]["geometry"]["coordinates"]),
    ).fetchall()
    pairs = []
    review_ids = {crop_id}
    for old in neighbors:
        evidence = verify(mask_features, old["dedup_features"])
        if evidence.get("phash_distance", 64) > 12:
            continue
        # Cross-photo geometry is useful evidence, but by default remains review:
        # repeated signatures can be distinct works even in the same sequence.
        decision = "review-strong-match" if evidence["verified"] else "review-weak-match"
        pairs.append((crop_id, old["id"], Jsonb(evidence), decision))
        review_ids.add(old["id"])
    if pairs:
        conn.execute(
            "INSERT INTO crawler.duplicate_pairs(candidate_id,reference_id,evidence,decision) VALUES "
            + ",".join(["(%s,%s,%s,%s)"] * len(pairs))
            + " ON CONFLICT DO NOTHING",
            [value for pair in pairs for value in pair],
        )
        conn.execute("UPDATE crawler.crops SET identity_state='review' WHERE id=ANY(%s::text[])", (sorted(review_ids),))
