"""PyTorch timing control preserving the original OI-20 upload protocol."""

import time

import numpy as np


class Pipeline:
    """Alternate two captured inputs. Only one optimizer step may be in flight."""

    def __init__(self, buffers, alternate, upload):
        self.images, self.labels = buffers
        self.alternate = alternate
        self.upload = upload

    def steps(self, dataset, indices, batches, batch_size):
        def prepare(offset):
            slot = (offset // batch_size) % 2
            order = indices[offset : offset + batch_size]
            count = len(order)
            batch = self.alternate if slot and count == batch_size else batches[count]
            start = time.perf_counter()
            x = self.images[slot, :count]
            y = self.labels[slot, :count]
            # Match Dataset.batch's float32 normalization directly in pinned memory.
            np.multiply(dataset.images[order], np.float32(1 / 255), out=x)
            np.take(dataset.labels, order, out=y)
            staging = time.perf_counter() - start
            self.upload(batch.x._t, batch.y._t, x, y)
            return batch, y, staging

        current = prepare(0)
        for offset in range(0, len(indices), batch_size):
            batch, labels, staging = current
            batch.run()
            try:
                # This touches only the other graph's idle inputs or a fresh tail.
                if offset + batch_size < len(indices):
                    current = prepare(offset + batch_size)
            finally:
                # Drain the graph even if staging failed. Read this step's metrics
                # before the next update can change the shared parameters.
                loss, predicted = batch.read()
            yield labels, loss, predicted, staging
