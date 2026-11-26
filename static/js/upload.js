// ============================================================
// AI CLOSET - Upload Page
// Flow:
// Image Preview
//      ↓
// /api/analyze
//      ↓
// AI Prediction
//      ↓
// Optional Manual Correction
//      ↓
// /api/save
// ============================================================


const $ = id => document.getElementById(id);


// Stores the complete response from /api/analyze
let current = null;


// ============================================================
// FILE SELECTION
// ============================================================

$("file").addEventListener("change", event => {

    const file = event.target.files[0];

    if (!file) {
        return;
    }


    // --------------------------------------------------------
    // Preview image
    // --------------------------------------------------------

    const imageURL = URL.createObjectURL(file);

    $("preview").src = imageURL;

    $("preview").hidden = false;

    $("dropText").hidden = true;


    // --------------------------------------------------------
    // Enable AI button
    // --------------------------------------------------------

    $("analyzeBtn").disabled = false;

    $("analyzeBtn").textContent = "Identify with AI";


    // --------------------------------------------------------
    // Reset previous result
    // --------------------------------------------------------

    current = null;

    $("resultBody").hidden = true;

    $("placeholder").hidden = false;

    $("err").hidden = true;


    // --------------------------------------------------------
    // Reset correction section
    // --------------------------------------------------------

    $("correctionBox").hidden = true;

});


// ============================================================
// ERROR DISPLAY
// ============================================================

function showError(message) {

    $("err").textContent = message;

    $("err").hidden = false;
}


// ============================================================
// AI ANALYSIS
// ============================================================

$("analyzeBtn").addEventListener(
    "click",
    async () => {

        const file = $("file").files[0];


        // ----------------------------------------------------
        // Make sure an image exists
        // ----------------------------------------------------

        if (!file) {

            showError(
                "Please choose an image first."
            );

            return;
        }


        // ----------------------------------------------------
        // Prepare upload
        // ----------------------------------------------------

        const formData = new FormData();

        formData.append(
            "image",
            file
        );


        // ----------------------------------------------------
        // Loading state
        // ----------------------------------------------------

        $("analyzeBtn").disabled = true;

        $("analyzeBtn").textContent =
            "Analysing…";

        $("err").hidden = true;


        try {

            // ------------------------------------------------
            // Send image to Flask
            // ------------------------------------------------

            const response = await fetch(
                "/api/analyze",
                {
                    method: "POST",
                    body: formData
                }
            );


            const data = await response.json();


            // ------------------------------------------------
            // Check server response
            // ------------------------------------------------

            if (!response.ok) {

                throw new Error(
                    data.error ||
                    "Unable to analyze the image."
                );
            }


            // ------------------------------------------------
            // Store result
            // ------------------------------------------------

            current = data;


            // =================================================
            // DISPLAY AI PREDICTION
            // =================================================

            $("pCat").textContent =
                data.category;


            // =================================================
            // CONFIDENCE
            // =================================================

            const confidence =
                Math.max(
                    0,
                    Math.min(
                        100,
                        Number(data.confidence) || 0
                    )
                );


            $("pConf").textContent =
                `${confidence.toFixed(1)}%`;


            $("pBar").style.width =
                `${confidence}%`;


            // =================================================
            // COLOUR
            // =================================================

            $("pColor").textContent =
                data.color || "Unknown";


            // =================================================
            // PATTERN
            // =================================================

            $("pPattern").textContent =
                data.pattern || "Unknown";


            // =================================================
            // HIDDEN VALUES FOR SAVING
            // =================================================

            $("fColor").value =
                data.color || "";

            $("fPattern").value =
                data.pattern || "";


            // =================================================
            // MANUAL CORRECTION
            // =================================================

            // Put AI prediction into correction dropdown,
            // but keep the dropdown hidden initially.

            if ($("fCat")) {

                $("fCat").value =
                    data.category;
            }


            // Hide manual correction initially
            $("correctionBox").hidden = true;


            // =================================================
            // MODEL SOURCE
            // =================================================

            if (data.source === "demo-fallback") {

                $("demoNote").hidden = false;

            } else {

                $("demoNote").hidden = true;
            }


            // =================================================
            // SHOW RESULT
            // =================================================

            $("placeholder").hidden = true;

            $("resultBody").hidden = false;


        } catch (error) {

            console.error(
                "AI analysis error:",
                error
            );

            showError(
                error.message ||
                "Something went wrong while analyzing the image."
            );


        } finally {

            // ------------------------------------------------
            // Restore button
            // ------------------------------------------------

            $("analyzeBtn").disabled = false;

            $("analyzeBtn").textContent =
                "Identify with AI";
        }

    }
);


// ============================================================
// MANUAL CORRECTION BUTTON
// ============================================================

$("editBtn").addEventListener(
    "click",
    () => {

        const box =
            $("correctionBox");


        if (box.hidden) {

            // Show correction controls
            box.hidden = false;

            $("editBtn").textContent =
                "✓ Hide correction";

        } else {

            // Hide correction controls
            box.hidden = true;

            $("editBtn").textContent =
                "✏️ Wrong prediction? Change it";
        }

    }
);


// ============================================================
// SAVE TO WARDROBE
// ============================================================

$("saveBtn").addEventListener(
    "click",
    async () => {


        // ----------------------------------------------------
        // Make sure analysis has completed
        // ----------------------------------------------------

        if (!current) {

            showError(
                "Please analyze the image first."
            );

            return;
        }


        // ----------------------------------------------------
        // Disable save button
        // ----------------------------------------------------

        $("saveBtn").disabled = true;

        $("saveBtn").textContent =
            "Adding to wardrobe…";

        $("err").hidden = true;


        try {

            // ------------------------------------------------
            // Determine final category
            // ------------------------------------------------

            const finalCategory =
                $("fCat").value ||
                current.category;


            // ------------------------------------------------
            // Prepare data
            // ------------------------------------------------

            const payload = {

                image_path:
                    current.image_path,

                category:
                    finalCategory,

                color:
                    $("fColor").value,

                pattern:
                    $("fPattern").value,

                // Original AI prediction
                predicted_category:
                    current.category,

                // AI confidence
                confidence:
                    current.confidence,

                // Model used
                source:
                    current.source
            };


            // ------------------------------------------------
            // Save to Flask
            // ------------------------------------------------

            const response = await fetch(
                "/api/save",
                {
                    method: "POST",

                    headers: {
                        "Content-Type":
                            "application/json"
                    },

                    body:
                        JSON.stringify(payload)
                }
            );


            const data =
                await response.json();


            // ------------------------------------------------
            // Check response
            // ------------------------------------------------

            if (!response.ok) {

                throw new Error(
                    data.error ||
                    "Could not save the item."
                );
            }


            // ------------------------------------------------
            // Success
            // ------------------------------------------------

            window.location =
                data.redirect;


        } catch (error) {

            console.error(
                "Save error:",
                error
            );

            showError(
                error.message ||
                "Could not save the item."
            );


            // Re-enable button
            $("saveBtn").disabled = false;

            $("saveBtn").textContent =
                "✓ Add to my wardrobe";
        }

    }
);