package io.github.mianalysis.mia.module.images.process;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtProvider;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.OrtSession.Result;
import ai.onnxruntime.OrtSession.SessionOptions;
import ai.onnxruntime.TensorInfo;
import com.drew.lang.annotations.Nullable;
import ij.CompositeImage;
import ij.IJ;
import ij.ImagePlus;
import ij.measure.Calibration;
import ij.process.ImageProcessor;
import io.github.mianalysis.mia.MIA;
import io.github.mianalysis.mia.module.AvailableModules;
import io.github.mianalysis.mia.module.Categories;
import io.github.mianalysis.mia.module.Category;
import io.github.mianalysis.mia.module.Module;
import io.github.mianalysis.mia.module.Modules;
import io.github.mianalysis.mia.module.images.transform.ExtractSubstack;
import io.github.mianalysis.mia.object.Workspace;
import io.github.mianalysis.mia.object.image.Image;
import io.github.mianalysis.mia.object.image.ImageFactory;
import io.github.mianalysis.mia.object.image.ImagePlusImage;
import io.github.mianalysis.mia.object.parameters.BooleanP;
import io.github.mianalysis.mia.object.parameters.ChoiceP;
import io.github.mianalysis.mia.object.parameters.FilePathP;
import io.github.mianalysis.mia.object.parameters.InputImageP;
import io.github.mianalysis.mia.object.parameters.OutputImageP;
import io.github.mianalysis.mia.object.parameters.Parameters;
import io.github.mianalysis.mia.object.parameters.SeparatorP;
import io.github.mianalysis.mia.object.parameters.text.IntegerP;
import io.github.mianalysis.mia.object.parameters.text.StringP;
import io.github.mianalysis.mia.object.refs.collections.ImageMeasurementRefs;
import io.github.mianalysis.mia.object.refs.collections.MetadataRefs;
import io.github.mianalysis.mia.object.refs.collections.ObjMeasurementRefs;
import io.github.mianalysis.mia.object.refs.collections.ObjMetadataRefs;
import io.github.mianalysis.mia.object.refs.collections.ParentChildRefs;
import io.github.mianalysis.mia.object.refs.collections.PartnerRefs;
import io.github.mianalysis.mia.object.system.Status;
import io.github.mianalysis.mia.process.imagej.ImageTiler;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;
import net.imagej.ImageJ;
import net.imagej.patcher.LegacyInjector;
import org.scijava.Priority;
import org.scijava.plugin.Plugin;

@Plugin(type = Module.class, priority = Priority.LOW, visible = true)
public class RunONNXModel extends Module {

    public static final String INPUT_SEPARATOR = "Image input";

    public static final String INPUT_IMAGE = "Input image";

    public static final String OUTPUT_SEPARATOR = "Image output";

    public static final String OUTPUT_IMAGE = "Output image";

    /**
     * By default images will be saved as floating point 32-bit (probabilities in
     * the range 0-1); however, they can be converted to 8-bit (probabilities in the
     * range 0-255) or 16-bit (probabilities in the range 0-65535). This is useful
     * for saving memory or if the output probability map will be passed to image
     * threshold module.
     */
    public static final String OUTPUT_BIT_DEPTH = "Output bit depth";

    public static final String OUTPUT_SUBSET_OF_CLASSES = "Output subset of classes";

    public static final String OUTPUT_CLASSES = "Output classes";

    public static final String MODEL_SEPARATOR = "Model controls";

    public static final String MODEL_PATH = "Model path";

    public static final String TILE_OVERLAP = "Tile overlap (px)";

    public static final String EXECUTION_SEPARATOR = "Execution controls";

    public static final String USE_GPU = "Use GPU";

    private String initialisedModelPath = "";

    private boolean initialisedUseGPU = false;

    private OrtEnvironment environment = null;

    private OrtSession session = null;

    public interface OutputBitDepths {
        String EIGHT = "8";
        String SIXTEEN = "16";
        String THIRTY_TWO = "32";

        String[] ALL = new String[] { EIGHT, SIXTEEN, THIRTY_TWO };
    }

    static {
        LegacyInjector.preinit();
    }

    public static void main(String[] args) {
        // Creating a new instance of ImageJ
        new ij.ImageJ();

        // Launching MIA
        new ImageJ().command().run("io.github.mianalysis.mia.MIA_", false);

        // Adding the current module to MIA's list of available modules.
        AvailableModules.addModuleName(RunONNXModel.class);
    }

    public RunONNXModel(Modules modules) {
        super("Run ONNX model", modules);
    }

    @Override
    public String getVersionNumber() {
        return "1.0.0";
    }

    @Override
    public String getDescription() {
        return "";
    }

    @Override
    public Category getCategory() {
        return Categories.IMAGES_PROCESS;
    }

    public static Image tileImage(OrtSession session, Image inputImage, int tileOverlap) throws OrtException {
        ImagePlus inputIpl = inputImage.getImagePlus();

        TensorInfo inputInfo = (TensorInfo) session.getInputInfo().get("input").getInfo();
        long[] inputShape = inputInfo.getShape();
        int inputWidth = (int) inputShape[2];
        int inputHeight = (int) inputShape[3];

        if (inputWidth <= tileOverlap || inputHeight <= tileOverlap) {
            MIA.log.writeWarning("Tile overlap (" + tileOverlap + ") equal to or greater than tile size (" + inputWidth + ", " + inputHeight + ").  Please reduce tile overlap.");
            return null;
        }

        if (inputIpl.getWidth() > inputWidth || inputIpl.getHeight() > inputHeight) {
            int xNumTiles = ImageTiler.getTileCount(inputIpl.getWidth(), tileOverlap, inputWidth);
            int yNumTiles = ImageTiler.getTileCount(inputIpl.getHeight(), tileOverlap, inputHeight);
            ImagePlus outputIpl = ImageTiler.tile(inputIpl, xNumTiles, yNumTiles, inputWidth, inputHeight, tileOverlap, tileOverlap, ImageTiler.TileAxes.T);
            return ImageFactory.createImage(inputImage.getName(), outputIpl);
        } else if (inputIpl.getWidth() == inputWidth || inputIpl.getHeight() == inputHeight) {
            return inputImage;
        } else {
            MIA.log.writeWarning("Input image smaller than minimum size of width = " + inputWidth + "px and height = " + inputHeight);

            return null;
        }
    }

    public static Image stitchImage(Image tiledImage, String outputImageName, int tileOverlap, int outputWidth, int outputHeight) {
        ImagePlus tiledIpl = tiledImage.getImagePlus();

        int tileWidth = tiledIpl.getWidth();
        int tileHeight = tiledIpl.getHeight();

        int xNumTiles = outputWidth == tileWidth ? 1 : ImageTiler.getTileCount(outputWidth, tileOverlap, tileWidth);
        int yNumTiles = outputHeight == tileHeight ? 1 : ImageTiler.getTileCount(outputHeight, tileOverlap, tileHeight);

        ImagePlus outputIpl = ImageTiler.stitch(tiledIpl, xNumTiles, yNumTiles, tileWidth, tileHeight, tileOverlap, tileOverlap, outputWidth, outputHeight, ImageTiler.TileAxes.T);

        return ImageFactory.createImage(outputImageName, outputIpl);
    }

    public static OnnxTensor getInputTensor(OrtEnvironment environment, OrtSession session, Image inputImage) throws OrtException {
        ImagePlus inputIpl = inputImage.getImagePlus();

        TensorInfo inputInfo = (TensorInfo) session.getInputInfo().get("input").getInfo();
        long[] inputShape = inputInfo.getShape();
        int inputChannels = (int) inputShape[1];
        int inputWidth = (int) inputShape[2]; // Do these need inverting since we transpose the image?
        int inputHeight = (int) inputShape[3];

        float[][][][] floatArray = new float[1][inputChannels][inputWidth][inputHeight];
        for (int c = 0; c < inputChannels; c++) {
            inputIpl.setC(c + 1);
            ImageProcessor inputIpr = inputIpl.getProcessor();
            for (int x = 0; x < inputWidth; x++) for (int y = 0; y < inputHeight; y++) floatArray[0][c][y][x] = inputIpr.getPixelValue(x, y);
        }

        return OnnxTensor.createTensor(environment, floatArray);
    }

    public static Image createEmptyOutputImage(OrtSession session, String outputImageName, Image inputImage, int bitDepth, @Nullable int[] classList) throws OrtException {
        ImagePlus ipl = inputImage.getImagePlus();

        TensorInfo outputInfo = (TensorInfo) session.getOutputInfo().get("target").getInfo();
        long[] outputShape = outputInfo.getShape();
        int nChannels = classList == null ? (int) outputShape[1] : classList.length;

        ImagePlus outputIpl = IJ.createHyperStack(outputImageName, ipl.getWidth(), ipl.getHeight(), nChannels, ipl.getNSlices(), ipl.getNFrames(), bitDepth);

        return ImageFactory.createImage(outputImageName, outputIpl);
    }

    public static Image getOutputImage(OrtSession session, Result outputMap, String outputImageName, int bitDepth, @Nullable int[] classList) throws OrtException {
        TensorInfo outputInfo = (TensorInfo) session.getOutputInfo().get("target").getInfo();
        long[] outputShape = outputInfo.getShape();
        int nChannels = classList == null ? (int) outputShape[1] : classList.length;
        int outputWidth = (int) outputShape[2];
        int outputHeight = (int) outputShape[3];

        float[][][][] output = (float[][][][]) outputMap.get(0).getValue();

        ImagePlus outputIpl = IJ.createHyperStack(outputImageName, outputWidth, outputHeight, nChannels, 1, 1, bitDepth);

        if (classList == null) {
            for (int c = 0; c < nChannels; c++) {
                outputIpl.setC(c + 1);
                ImageProcessor outputIpr = outputIpl.getProcessor();
                for (int x = 0; x < outputWidth; x++) for (int y = 0; y < outputHeight; y++) if (bitDepth == 8) outputIpr.set(x, y, (int) Math.round(output[0][c][y][x] * 255));
                else if (bitDepth == 16) outputIpr.setf(x, y, (int) Math.round(output[0][c][y][x] * 65535));
                else if (bitDepth == 32) outputIpr.setf(x, y, output[0][c][y][x]);
            }
        } else {
            for (int cIdx = 0; cIdx < classList.length; cIdx++) {
                outputIpl.setC(cIdx + 1);
                int c = classList[cIdx];
                ImageProcessor outputIpr = outputIpl.getProcessor();
                for (int x = 0; x < outputWidth; x++) for (int y = 0; y < outputHeight; y++) if (bitDepth == 8) outputIpr.set(x, y, (int) Math.round(output[0][c - 1][y][x] * 255));
                else if (bitDepth == 16) outputIpr.setf(x, y, (int) Math.round(output[0][c - 1][y][x] * 65535));
                else if (bitDepth == 32) outputIpr.setf(x, y, output[0][c - 1][y][x]);
            }
        }

        return ImageFactory.createImage(outputImageName, outputIpl);
    }

    public static void addSliceToStack(Image imageStack, Image imageSlice, int slice, int frame) {
        ImagePlus stackIpl = imageStack.getImagePlus();
        ImagePlus sliceIpl = imageSlice.getImagePlus();

        for (int c = 0; c < sliceIpl.getNChannels(); c++) {
            stackIpl.setPosition(c + 1, slice + 1, frame + 1);
            sliceIpl.setPosition(c + 1, 1, 1);
            stackIpl.setProcessor(sliceIpl.getProcessor());
        }
    }

    @Override
    public Status process(Workspace workspace) {
        // Getting parameters
        String inputImageName = parameters.getValue(INPUT_IMAGE, workspace);
        String outputImageName = parameters.getValue(OUTPUT_IMAGE, workspace);
        String outputBitDepth = parameters.getValue(OUTPUT_BIT_DEPTH, workspace);
        boolean outputSubsetOfClasses = parameters.getValue(OUTPUT_SUBSET_OF_CLASSES, workspace);
        String outputClasses = parameters.getValue(OUTPUT_CLASSES, workspace);
        String modelPath = parameters.getValue(MODEL_PATH, workspace);
        int tileOverlap = parameters.getValue(TILE_OVERLAP, workspace);
        boolean useGPU = parameters.getValue(USE_GPU, workspace);

        int bitDepth = Integer.parseInt(outputBitDepth);

        int[] classList = null;
        if (outputSubsetOfClasses) {
            outputClasses = outputClasses.trim();
            String[] strClassList = outputClasses.split(",");
            classList = new int[strClassList.length];
            for (int i = 0; i < strClassList.length; i++) classList[i] = Integer.parseInt(strClassList[i]);
        }

        // Getting input image
        Image inputImage = workspace.getImages().get(inputImageName).duplicate(inputImageName);

        // Converting to 32-bit if necessary
        int inputBitDepth = inputImage.getImagePlus().getBitDepth();
        if (inputImage.getImagePlus().getBitDepth() != 32) {
            inputImage.setImagePlus(new CompositeImage(inputImage.getImagePlus()));
            ImageTypeConverter.process(inputImage.getImagePlus(), 32, ImageTypeConverter.ScalingModes.CLIP);
            switch (inputBitDepth) {
                case 8:
                    ImageMath.process(inputImage, ImageMath.CalculationModes.DIVIDE, 255);
                    break;
                case 16:
                    ImageMath.process(inputImage, ImageMath.CalculationModes.DIVIDE, 65535);
                    break;
            }
        }

        try {
            if (environment == null) environment = OrtEnvironment.getEnvironment();

            if (session == null || !initialisedModelPath.equals(modelPath) || initialisedUseGPU != useGPU) {
                SessionOptions sessionOptions = new OrtSession.SessionOptions();
                if (useGPU) {
                    Set<OrtProvider> providers = OrtEnvironment.getAvailableProviders();
                    if (providers.contains(OrtProvider.CORE_ML)) sessionOptions.addCoreML();
                    if (providers.contains(OrtProvider.CUDA)) sessionOptions.addCUDA();
                }

                session = environment.createSession(modelPath, sessionOptions);

                initialisedModelPath = modelPath;
                initialisedUseGPU = useGPU;

            }

            // Tiling image if necessary
            Image tiledInputImage = tileImage(session, inputImage, tileOverlap);
            if (tiledInputImage == null) return Status.FAIL;

            Image tiledOutputImage = createEmptyOutputImage(session, "Tiled output", tiledInputImage, bitDepth, classList);

            int count = 0;
            int total = (int) (tiledInputImage.getNSlices() * tiledInputImage.getNFrames());
            for (int z = 0; z < tiledInputImage.getNSlices(); z++) {
                for (int t = 0; t < tiledInputImage.getNFrames(); t++) {
                    Image inputSlice = ExtractSubstack.extractSubstack(tiledInputImage, "Tiled slice", "1-end", String.valueOf(z + 1), String.valueOf(t + 1));

                    // Preparing input data
                    OnnxTensor inputTensor = getInputTensor(environment, session, inputSlice);

                    // Running model
                    HashMap<String, OnnxTensor> inputMap = new HashMap<>();
                    String inputName = session.getInputNames().iterator().next();
                    inputMap.put(inputName, inputTensor);
                    Result outputMap = session.run(inputMap);

                    // Preparing output data
                    Image outputSlice = getOutputImage(session, outputMap, outputImageName, bitDepth, classList);

                    // Putting slice into tiledOutputImage
                    addSliceToStack(tiledOutputImage, outputSlice, z, t);

                    writeProgressStatus(++count, total, "slices");

                    inputTensor.close();
                }
            }

            Image outputImage = stitchImage(tiledOutputImage, outputImageName, tileOverlap, (int) inputImage.getWidth(), (int) inputImage.getHeight());

            if (outputImage instanceof ImagePlusImage) {
                Calibration inputCalibration = inputImage.getImagePlus().getCalibration();
                Calibration outputCalibration = new Calibration();
                outputCalibration.fps = inputCalibration.fps;
                outputCalibration.frameInterval = inputCalibration.frameInterval;
                outputCalibration.pixelDepth = inputCalibration.pixelDepth;
                outputCalibration.pixelWidth = inputCalibration.pixelWidth;
                outputCalibration.pixelHeight = inputCalibration.pixelHeight;
                outputCalibration.setUnit(inputCalibration.getUnit());
                outputImage.getImagePlus().setCalibration(outputCalibration);
            } else {
                MIA.log.writeWarning("Can't apply calibration to output image (RunONNXModel)");
            }

            workspace.addImage(outputImage);

            // If the image is being saved as a new image, adding it to the workspace
            if (showOutput) outputImage.show();

            return Status.PASS;
        } catch (OrtException e) {
            MIA.log.writeError(e);
            return Status.FAIL;
        }
    }

    @Override
    protected void initialiseParameters() {
        parameters.add(new SeparatorP(INPUT_SEPARATOR, this));
        parameters.add(new InputImageP(INPUT_IMAGE, this));

        parameters.add(new SeparatorP(OUTPUT_SEPARATOR, this));
        parameters.add(new OutputImageP(OUTPUT_IMAGE, this));
        parameters.add(
            new ChoiceP(
                OUTPUT_BIT_DEPTH,
                this,
                OutputBitDepths.THIRTY_TWO,
                OutputBitDepths.ALL,
                "By default images will be saved as floating point 32-bit (probabilities in the range 0-1); however, they can be converted to 8-bit (probabilities in the range 0-255) or 16-bit (probabilities in the range 0-65535).  This is useful for saving memory or if the output probability map will be passed to image threshold module."
            )
        );
        parameters.add(new BooleanP(OUTPUT_SUBSET_OF_CLASSES, this, false));
        parameters.add(new StringP(OUTPUT_CLASSES, this));

        parameters.add(new SeparatorP(MODEL_SEPARATOR, this));
        parameters.add(new FilePathP(MODEL_PATH, this));
        parameters.add(new IntegerP(TILE_OVERLAP, this, 64));

        parameters.add(new SeparatorP(EXECUTION_SEPARATOR, this));
        parameters.add(new BooleanP(USE_GPU, this, false));
    }

    @Override
    public Parameters updateAndGetParameters() {
        Workspace workspace = null;

        Parameters returnedParameters = new Parameters();
        returnedParameters.add(parameters.getParameter(INPUT_SEPARATOR));
        returnedParameters.add(parameters.getParameter(INPUT_IMAGE));

        returnedParameters.add(parameters.getParameter(OUTPUT_SEPARATOR));
        returnedParameters.add(parameters.getParameter(OUTPUT_IMAGE));
        returnedParameters.add(parameters.getParameter(OUTPUT_BIT_DEPTH));
        returnedParameters.add(parameters.getParameter(OUTPUT_SUBSET_OF_CLASSES));
        if ((boolean) parameters.getValue(OUTPUT_SUBSET_OF_CLASSES, workspace)) returnedParameters.add(parameters.getParameter(OUTPUT_CLASSES));

        returnedParameters.add(parameters.getParameter(MODEL_SEPARATOR));
        returnedParameters.add(parameters.getParameter(MODEL_PATH));
        returnedParameters.add(parameters.getParameter(TILE_OVERLAP));

        returnedParameters.add(parameters.getParameter(EXECUTION_SEPARATOR));
        returnedParameters.add(parameters.getParameter(USE_GPU));

        return returnedParameters;
    }

    @Override
    public ImageMeasurementRefs updateAndGetImageMeasurementRefs() {
        return null;
    }

    @Override
    public ObjMeasurementRefs updateAndGetObjectMeasurementRefs() {
        return null;
    }

    @Override
    public ObjMetadataRefs updateAndGetObjectMetadataRefs() {
        return null;
    }

    @Override
    public MetadataRefs updateAndGetMetadataReferences() {
        return null;
    }

    @Override
    public ParentChildRefs updateAndGetParentChildRefs() {
        return null;
    }

    @Override
    public PartnerRefs updateAndGetPartnerRefs() {
        return null;
    }

    @Override
    public boolean verify() {
        return true;
    }
}
