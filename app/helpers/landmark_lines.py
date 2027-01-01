"""Lines between the points of a dense landmark model, for "Show Landmarks"."""

from __future__ import annotations

import cv2
import numpy as np
import torch

# Lines between the 729 points of Google's GNM Landmark Regressor (GLR v4.0): the
# "connectivity" list of its metadata.json (637 lines, Apache 2.0), stored as chains.
# Each chain is a path from point to point; an indented row continues the previous one.
_GLR_729_CHAINS = """
9 10 11 12 13 14 15 16 17 18 22 21 20 19 4 3 0 1 8 146 147 148 127 126 125 124 123
  122 143 121 120 119 118 108 109 110 111 112 113 114 115 72 71 70 69 68 0 452 453
  454 455 456 493 492 491 490 489 488 487 108 92 91 116 90 89 77 76 75 74 71
18 145 23 24 25 26 27 28 29 30 31 32 33 2 6 5 7 4 405 406 407 408 404 403 402 401
  400 399 398 397 396 395 432 433 434 405
19 49 48 47 9 2 395
23 56 57 58 59 60 61 62 63 64 65 66 67 78 79 80 81 82 83 84 85 86 155 153 87 97 98
  99 100 101 102 107 106 105 152 104 103 154 219 86
56 97
78 462 463 464 465 466 467 468 469 526 524 470 478 479 480 481 482 102 96 95 94 93
  88 144 73 55 54 53 52 51 3 436 437 438 439 440 457 518 471 475 476 477 96 92 474
  494 473 472 461 460 459 458 455
107 486 485 523 484 483 525 590 469
117 126
128 127 503 502 501 500 499 517 498 497 496 118 137 138 139 140 141 142 136 135 134
  133 132 131 130 129 128 504 505 506 507 508 509 510 511 516 515 514 513 512 137
204 205 206 207 208 209 210 211 212
220 221 222 223 224 225
286 285 284 283 282 641 642 643 644
309 303 302 301 300 299 655 656 657 658 663
310 308 307 306 305 304 659 660 661 662 664
331 348 347 346 345 691 692 693 681
334 355 356 335 336 684 700 699 683
338 339 326 340 341 688 677 687 686
343 329 328 327 342 678 679 680 689
357 358 374 375 376 377 372 373 371 364 378 362
359 360 361 368 377 712 705 704 703
363 379 370 390 387 386 388 385 380 382
366 365 367 369 372 713 711 709 710
376 717 716 702 701
384 381 383 389 392 391 393 394
404 519 409 410 411 412 413 414 415 416 417 418 33 67 451 450 449 448 447 446 445
  444 443 442 441 409
441 478
495 503
575 576 577 578 579 580 581 582 583
591 592 593 594 595 596
706 718 708 715 373 387 728 714 719 707
722 720 725 726 386 392 727 723 721 724
1 149 150 151 72 117 148 495 456 522 521 520 1
34 35 50 39 40 46 45 44 43 42 41 202 38 37 36 34
156 157 158 159 160 161 162 163 164 203 165 166 167 168 169 156
170 171 172 173 174 175 176 201 177 178 179 180 181 182 186 185 184 183 170
187 188 189 190 191 192 193 194 195 196 197 198 199 200 187
213 214 215 216 217 218 213
226 227 228 229 230 231 232 239 238 237 236 235 234 233 603 604 605 606 607 608 602
  601 600 599 598 597 226
291 292 293 294 295 296 297 298 291
311 312 313 314 315 316 317 318 319 320 672 671 670 669 668 667 666 665 311
419 420 435 424 425 431 430 429 428 427 426 573 423 422 421 419
527 528 529 530 531 532 533 534 535 574 536 537 538 539 540 527
541 542 543 544 545 546 547 572 548 549 550 551 552 553 557 556 555 554 541
558 559 560 561 562 563 564 565 566 567 568 569 570 571 558
584 585 586 587 588 589 584
647 648 649 650 651 652 653 654 647
"""


def _segments(chains: str) -> np.ndarray:
    """Turn the chains into an (N, 2) array of point numbers, one row per line."""
    rows = chains.replace("\n  ", " ").split("\n")
    paths = [[int(n) for n in row.split()] for row in rows if row]
    return np.array([pair for path in paths for pair in zip(path, path[1:])], np.int32)


# Number of points of a model -> its lines. Models without a list keep plain dots.
LANDMARK_LINES = {729: _segments(_GLR_729_CHAINS)}

LINE_COLOR_RGB = (0, 200, 255)
DOT_COLOR_RGB = (255, 255, 0)
_SHIFT = 4  # cv2 draws with 1/16 pixel precision


def paint_landmark_lines(img: torch.Tensor, keypoints) -> None:
    """Draw the lines and the dots of one face on ``img`` (H, W, RGB), in place.

    Everything is drawn once on the CPU, on the part of the picture that holds the face,
    then blended in a single step: one transfer instead of one per point.
    """
    points = np.asarray(keypoints, dtype=np.float32)[:, :2]
    height, width = img.shape[:2]
    valid = np.isfinite(points).all(axis=1)
    if not valid.any():
        return

    # Thickness follows the size of the face, so that 4K and close-ups stay readable.
    face_size = float(np.ptp(points[valid], axis=0).max())
    thickness = max(1, round(face_size / 700))
    radius = max(1.0, face_size / 450)

    margin = thickness + int(radius) + 2
    low = np.floor(points[valid].min(axis=0)) - margin
    high = np.ceil(points[valid].max(axis=0)) + margin + 1
    x0, y0 = (int(v) for v in np.clip(low, 0, (width, height)))
    x1, y1 = (int(v) for v in np.clip(high, 0, (width, height)))
    if x0 >= x1 or y0 >= y1:
        return

    scale = 1 << _SHIFT
    fixed = np.zeros(points.shape, np.int32)
    fixed[valid] = np.round((points[valid] - (x0, y0)) * scale)

    lines = np.zeros((y1 - y0, x1 - x0), np.uint8)
    dots = np.zeros_like(lines)
    segments = LANDMARK_LINES[len(points)]
    segments = segments[valid[segments].all(axis=1)]
    cv2.polylines(
        lines, list(fixed[segments]), False, 255, thickness, cv2.LINE_AA, _SHIFT
    )
    for x, y in fixed[valid].tolist():
        cv2.circle(dots, (x, y), round(radius * scale), 255, -1, cv2.LINE_AA, _SHIFT)

    masks = torch.from_numpy(np.stack((lines, dots))).to(img.device)
    alpha = masks.to(torch.float32).div_(255.0).unsqueeze(-1)
    region = img[y0:y1, x0:x1]
    blended = region.to(torch.float32)
    for layer, color in zip(alpha, (LINE_COLOR_RGB, DOT_COLOR_RGB)):
        target = torch.tensor(color, dtype=torch.float32, device=img.device)
        blended = torch.lerp(blended, target.expand_as(blended), layer)
    if not img.is_floating_point():
        blended = blended.round_()
    region.copy_(blended)
