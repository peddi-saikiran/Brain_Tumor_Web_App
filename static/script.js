document.addEventListener("DOMContentLoaded", () => {

    const imageInput = document.getElementById("imageInput");
    const dropArea = document.getElementById("dropArea");
    const previewContainer = document.getElementById(
        "previewContainer"
    );
    const imagePreview = document.getElementById("imagePreview");
    const fileName = document.getElementById("fileName");
    const uploadForm = document.getElementById("uploadForm");
    const predictButton = document.getElementById("predictButton");
    const loading = document.getElementById("loading");
    const uploadError = document.getElementById("uploadError");

    if (!imageInput || !uploadForm) {
        return;
    }

    const maxSize = 10 * 1024 * 1024;

    let previewURL = null;

    function validateFile(file) {

        if (!file) {
            return "Please select an MRI image.";
        }

        const validExtension = /\.(jpg|jpeg|png|webp|bmp)$/i;

        if (!validExtension.test(file.name)) {
            return "Please select a valid image file.";
        }

        if (file.size > maxSize) {
            return "Maximum file size is 10 MB.";
        }

        return null;
    }

    function showPreview(file) {

        const error = validateFile(file);

        if (error) {

            uploadError.textContent = error;
            uploadError.hidden = false;
            previewContainer.hidden = true;
            imageInput.value = "";

            return;
        }

        uploadError.hidden = true;

        if (previewURL) {
            URL.revokeObjectURL(previewURL);
        }

        previewURL = URL.createObjectURL(file);

        imagePreview.src = previewURL;

        fileName.textContent = file.name;

        previewContainer.hidden = false;
    }

    imageInput.addEventListener("change", () => {

        showPreview(imageInput.files[0]);

    });

    dropArea.addEventListener("dragover", (event) => {

        event.preventDefault();

        dropArea.classList.add("dragover");

    });

    dropArea.addEventListener("dragleave", () => {

        dropArea.classList.remove("dragover");

    });

    dropArea.addEventListener("drop", (event) => {

        event.preventDefault();

        dropArea.classList.remove("dragover");

        const file = event.dataTransfer.files[0];

        if (!file) {
            return;
        }

        const error = validateFile(file);

        if (error) {

            uploadError.textContent = error;
            uploadError.hidden = false;

            return;
        }

        const transfer = new DataTransfer();

        transfer.items.add(file);

        imageInput.files = transfer.files;

        showPreview(file);

    });

    uploadForm.addEventListener("submit", (event) => {

        const error = validateFile(imageInput.files[0]);

        if (error) {

            event.preventDefault();

            uploadError.textContent = error;

            uploadError.hidden = false;

            return;
        }

        uploadError.hidden = true;

        predictButton.disabled = true;

        predictButton.textContent = "Analyzing...";

        loading.hidden = false;

    });

    window.addEventListener("pageshow", () => {

        predictButton.disabled = false;

        predictButton.textContent = "Analyze MRI Image";

        loading.hidden = true;

    });

});