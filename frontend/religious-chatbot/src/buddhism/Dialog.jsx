import { useEffect, useRef } from "react";
import { FaXmark } from "react-icons/fa6";

/** Native modal dialog: keeps focus inside and closes on Escape or a tap outside. */
export function Dialog({ title, onClose, closeLabel, className = "", children }) {
  const ref = useRef(null);
  useEffect(() => {
    const dialog = ref.current;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  return (
    <dialog ref={ref} className={`dialog ${className}`} aria-label={title}
      onCancel={(e) => { e.preventDefault(); onClose(); }}
      onClick={(e) => { if (e.target === ref.current) onClose(); }}>
      <div className="dialog-body">
        <header>
          <h2>{title}</h2>
          <button type="button" className="icon-button" onClick={onClose} aria-label={closeLabel}><FaXmark /></button>
        </header>
        {children}
      </div>
    </dialog>
  );
}
