
import * as tf from "@tensorflow/tfjs";
import * as cocoSsd from "@tensorflow-models/coco-ssd";

let modelPromise = null;
let queue = Promise.resolve();

function initialize() {
  if (!modelPromise) {
    modelPromise = (async () => {
      await tf.setBackend("cpu");
      await tf.ready();

      return cocoSsd.load({
        base: "lite_mobilenet_v2",
      });
    })().catch((error) => {
      modelPromise = null;
      throw error;
    });
  }

  return modelPromise;
}

self.onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      const model = await initialize();

      if (data.type === "init") {
        self.postMessage({
          type: "ready",
          id: data.id,
        });

        return;
      }

      if (data.type === "scan") {
        const image = new ImageData(
          new Uint8ClampedArray(data.pixels),
          data.width,
          data.height
        );

        const tensor = tf.browser.fromPixels(image);

        try {
          const predictions = await model.detect(
            tensor,
            20,
            0.45
          );

          self.postMessage({
            type: "results",
            id: data.id,
            predictions,
          });
        } finally {
          tensor.dispose();
        }
      }
    } catch (error) {
      self.postMessage({
        type: "error",
        id: data.id,
        message: error.message || "Vision model failed",
      });
    }
  });
};
