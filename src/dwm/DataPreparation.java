/*
 * Click nbfs://nbhost/SystemFileSystem/Templates/Licenses/license-default.txt to change this license
 * Click nbfs://nbhost/SystemFileSystem/Templates/Classes/Class.java to edit this template
 */
package dwm;

/**
 *
 * @author Mantaka Nusaiba
 */
import weka.core.Instances;
import weka.core.converters.ArffSaver;
import weka.core.converters.CSVLoader;
import java.io.File;

public class DataPreparation {

    static final String DATA_DIR  = "data/";
    static final String CSV_FILE  = DATA_DIR + "dwm_derived_data.csv";
    static final String ARFF_FILE = DATA_DIR + "court_cases.arff";

    public Instances prepare() throws Exception {
        printHeader("STEP 1 - Data Loading");

        // Load the CSV file using WEKA CSVLoader
        System.out.println("-> Loading file: " + CSV_FILE);
        CSVLoader loader = new CSVLoader();
        loader.setSource(new File(CSV_FILE));
        Instances raw = loader.getDataSet();

        System.out.println("   Instances loaded : " + raw.numInstances());
        System.out.println("   Attributes found : " + raw.numAttributes());

        // Print all column names 
        System.out.println("\n   Columns detected:");
        for (int i = 0; i < raw.numAttributes(); i++) {
            String type = raw.attribute(i).isNumeric()  ? "Numeric" :
                          raw.attribute(i).isNominal()  ? "Nominal" :
                          raw.attribute(i).isString()   ? "String"  : "Other";
            System.out.println("     [" + i + "] "
                    + raw.attribute(i).name() + "  (" + type + ")");
        }

        // Save raw loaded data as ARFF
        // (After preprocessing, the ARFF will be overwritten with clean version)
        new File(DATA_DIR).mkdirs();
        ArffSaver saver = new ArffSaver();
        saver.setInstances(raw);
        saver.setFile(new File(ARFF_FILE));
        saver.writeBatch();
        System.out.println("\n   Raw ARFF saved -> " + ARFF_FILE);

        return raw;
    }

    static void printHeader(String title) {
        System.out.println("\n=======================================================");
        System.out.println("  " + title);
        System.out.println("=======================================================");
    }
}